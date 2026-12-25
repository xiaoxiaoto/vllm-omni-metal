# SPDX-License-Identifier: Apache-2.0
"""Generic critical-path profiling and Roofline analysis for native Metal AR workers."""

from __future__ import annotations

import math
import statistics
import subprocess
from dataclasses import asdict, dataclass
from functools import wraps
from time import perf_counter
from typing import Any

# Published nominal Apple Silicon unified-memory bandwidth (GB/s) and FP16/BF16 peak TFLOPS.
# Callers may override both values explicitly for exact SKU variants (e.g. binned GPU core counts).
_APPLE_SILICON_SPECS: tuple[tuple[str, float, float], ...] = (
    ("Apple M4 Ultra", 819.0, 73.6),
    ("Apple M4 Max", 546.0, 36.8),
    ("Apple M4 Pro", 273.0, 18.4),
    ("Apple M4", 120.0, 9.2),
    ("Apple M3 Ultra", 800.0, 54.0),
    ("Apple M3 Max", 400.0, 28.4),
    ("Apple M3 Pro", 150.0, 12.8),
    ("Apple M3", 100.0, 7.1),
    ("Apple M2 Ultra", 800.0, 54.4),
    ("Apple M2 Max", 400.0, 27.2),
    ("Apple M2 Pro", 200.0, 13.6),
    ("Apple M2", 100.0, 7.2),
    ("Apple M1 Ultra", 800.0, 42.0),
    ("Apple M1 Max", 400.0, 20.8),
    ("Apple M1 Pro", 200.0, 10.4),
    ("Apple M1", 68.25, 5.2),
)


@dataclass(frozen=True)
class HardwareSpec:
    chip_name: str
    memory_bytes: int
    peak_bandwidth_gbps: float
    peak_fp16_tflops: float
    source: str = "detected"

    @property
    def ridge_point_flops_per_byte(self) -> float:
        return (self.peak_fp16_tflops * 1e12) / (self.peak_bandwidth_gbps * 1e9)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ridge_point_flops_per_byte"] = round(self.ridge_point_flops_per_byte, 3)
        return data


@dataclass(frozen=True)
class ModelGeometry:
    total_param_bytes: int
    linear_weight_bytes: int
    linear_macs_per_token: int
    lm_head_weight_bytes: int
    lm_head_macs_per_seq: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    kv_dtype_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelGeometry:
        return cls(**data)


def _sysctl_str(key: str) -> str:
    try:
        output = subprocess.check_output(
            ["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL
        )
        return output.strip()
    except Exception:
        return ""


def detect_hardware_spec(
    *,
    peak_bandwidth_gbps: float | None = None,
    peak_fp16_tflops: float | None = None,
) -> HardwareSpec:
    """Detect Apple Silicon Roofline parameters, with optional explicit overrides."""
    chip_name = _sysctl_str("machdep.cpu.brand_string") or "Unknown Apple Silicon"
    mem_str = _sysctl_str("hw.memsize")
    memory_bytes = int(mem_str) if mem_str.isdigit() else 0

    matched_bw: float | None = None
    matched_tflops: float | None = None
    for prefix, bw, tflops in _APPLE_SILICON_SPECS:
        if prefix.lower() in chip_name.lower():
            matched_bw = bw
            matched_tflops = tflops
            break

    if peak_bandwidth_gbps is not None and peak_bandwidth_gbps <= 0:
        raise ValueError("peak_bandwidth_gbps must be positive")
    if peak_fp16_tflops is not None and peak_fp16_tflops <= 0:
        raise ValueError("peak_fp16_tflops must be positive")

    if peak_bandwidth_gbps is not None or peak_fp16_tflops is not None:
        source = "override"
    elif matched_bw is not None:
        source = "detected"
    else:
        source = "fallback"

    return HardwareSpec(
        chip_name=chip_name,
        memory_bytes=memory_bytes,
        peak_bandwidth_gbps=peak_bandwidth_gbps
        if peak_bandwidth_gbps is not None
        else (matched_bw or 200.0),
        peak_fp16_tflops=peak_fp16_tflops
        if peak_fp16_tflops is not None
        else (matched_tflops or 10.0),
        source=source,
    )


def compute_step_roofline(
    geometry: ModelGeometry,
    hardware: HardwareSpec,
    *,
    seq_lens: list[int],
    query_lens: list[int],
    observed_ms: float,
) -> dict[str, Any]:
    """Compute exact analytical FLOPs, memory traffic, and Roofline bounds for one step."""
    if not seq_lens or len(seq_lens) != len(query_lens):
        raise ValueError("seq_lens and query_lens must be non-empty and match in length")
    if any(q <= 0 or s <= 0 or q > s for q, s in zip(query_lens, seq_lens, strict=True)):
        raise ValueError("each step must satisfy 0 < query_len <= seq_len")
    if observed_ms <= 0 or not math.isfinite(observed_ms):
        raise ValueError("observed_ms must be a positive finite number")

    batch_size = len(seq_lens)
    num_tokens = sum(query_lens)

    gemm_flops = (
        2 * num_tokens * geometry.linear_macs_per_token
        + 2 * batch_size * geometry.lm_head_macs_per_seq
    )
    attn_flops = 0.0
    for q_len, s_len in zip(query_lens, seq_lens, strict=True):
        # Causal attention averages (s_len - (q_len - 1) / 2) attended keys per query token.
        avg_attended = s_len - (q_len - 1) / 2.0
        attn_flops += (
            4.0
            * geometry.num_layers
            * geometry.num_heads
            * geometry.head_dim
            * q_len
            * avg_attended
        )
    total_flops = float(gemm_flops) + attn_flops

    weight_bytes = geometry.linear_weight_bytes + geometry.lm_head_weight_bytes
    kv_per_token_bytes = (
        geometry.num_layers
        * 2
        * geometry.num_kv_heads
        * geometry.head_dim
        * geometry.kv_dtype_bytes
    )
    kv_read_bytes = kv_per_token_bytes * sum(seq_lens)
    kv_write_bytes = kv_per_token_bytes * num_tokens
    total_bytes = max(1, weight_bytes + kv_read_bytes + kv_write_bytes)

    arithmetic_intensity = total_flops / total_bytes
    mem_bound_ms = (total_bytes / (hardware.peak_bandwidth_gbps * 1e9)) * 1000.0
    compute_bound_ms = (total_flops / (hardware.peak_fp16_tflops * 1e12)) * 1000.0
    roofline_lower_bound_ms = max(mem_bound_ms, compute_bound_ms)

    observed_s = observed_ms / 1000.0
    achieved_bw_gbps = (total_bytes / observed_s) / 1e9
    achieved_tflops = (total_flops / observed_s) / 1e12
    efficiency_pct = (roofline_lower_bound_ms / observed_ms) * 100.0
    max_fixed_work_speedup = (
        observed_ms / roofline_lower_bound_ms if roofline_lower_bound_ms > 0 else 0.0
    )

    regime = (
        "compute_bound"
        if arithmetic_intensity >= hardware.ridge_point_flops_per_byte
        else "memory_bound"
    )
    return {
        "batch_size": batch_size,
        "num_tokens": num_tokens,
        "total_flops": total_flops,
        "gemm_flops": float(gemm_flops),
        "attention_flops": attn_flops,
        "weight_bytes": weight_bytes,
        "kv_read_bytes": kv_read_bytes,
        "kv_write_bytes": kv_write_bytes,
        "total_bytes": total_bytes,
        "arithmetic_intensity_flops_per_byte": round(arithmetic_intensity, 3),
        "ridge_point_flops_per_byte": round(hardware.ridge_point_flops_per_byte, 3),
        "regime": regime,
        "memory_bound_ms": round(mem_bound_ms, 4),
        "compute_bound_ms": round(compute_bound_ms, 4),
        "roofline_lower_bound_ms": round(roofline_lower_bound_ms, 4),
        "observed_ms": round(observed_ms, 4),
        "achieved_bandwidth_gbps": round(achieved_bw_gbps, 3),
        "achieved_tflops": round(achieved_tflops, 4),
        "roofline_efficiency_pct": round(efficiency_pct, 2),
        "max_fixed_work_speedup": round(max_fixed_work_speedup, 2),
    }


def amdahl_breakdown(total_ms: float, components_ms: dict[str, float]) -> list[dict[str, Any]]:
    """Compute share and Amdahl's Law maximum speedup ceiling for each component."""
    if total_ms <= 0 or not math.isfinite(total_ms):
        raise ValueError("total_ms must be a positive finite number")
    rows = []
    for name, value in sorted(components_ms.items(), key=lambda item: item[1], reverse=True):
        clamped = max(0.0, float(value))
        share = min(1.0, clamped / total_ms)
        ceiling = (1.0 / (1.0 - share)) if share < 0.9999 else float("inf")
        rows.append(
            {
                "component": name,
                "ms": round(clamped, 4),
                "share_pct": round(share * 100.0, 2),
                "amdahl_ceiling_speedup": round(ceiling, 2) if math.isfinite(ceiling) else None,
            }
        )
    return rows


def summarize_phase_steps(
    steps: list[dict[str, Any]],
    geometry: ModelGeometry,
    hardware: HardwareSpec,
) -> dict[str, Any]:
    """Aggregate recorded steps by phase (prefill / decode) with Roofline & Amdahl metrics."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for step in steps:
        grouped.setdefault(step["phase"], []).append(step)

    summary: dict[str, Any] = {}
    for phase, items in grouped.items():
        async_items = [s for s in items if not s.get("sync_ops", False)]
        sync_items = [s for s in items if s.get("sync_ops", False)]
        primary = async_items or sync_items

        total_vals = [s["total_step_ms"] for s in primary]
        median_total_ms = statistics.median(total_vals)
        mean_total_ms = statistics.fmean(total_vals)
        median_tokens = statistics.median([s["num_tokens"] for s in primary])
        tokens_per_sec = (
            sum(s["num_tokens"] for s in primary) / (sum(total_vals) / 1000.0)
            if sum(total_vals) > 0
            else 0.0
        )

        stage_keys = (
            "state_update_ms",
            "input_prep_and_overhead_ms",
            "forward_host_enqueue_ms",
            "forward_gpu_drain_ms",
            "logits_and_sample_ms",
            "output_and_payload_ms",
        )
        stage_medians = {
            key.removesuffix("_ms"): statistics.median([s[key] for s in primary])
            for key in stage_keys
        }
        forward_total_median = statistics.median([s["forward_total_ms"] for s in primary])
        host_enqueue_ratio_pct = (
            (stage_medians["forward_host_enqueue"] / forward_total_median) * 100.0
            if forward_total_median > 0
            else 0.0
        )

        # Pick representative step closest to median total latency for exact Roofline geometry.
        rep = min(primary, key=lambda s: abs(s["total_step_ms"] - median_total_ms))
        roofline = compute_step_roofline(
            geometry,
            hardware,
            seq_lens=rep["seq_lens"],
            query_lens=rep["query_lens"],
            observed_ms=median_total_ms,
        )

        op_breakdown: list[dict[str, Any]] = []
        op_calls: dict[str, int] = {}
        sync_forward_median_ms: float | None = None
        if sync_items:
            categories = sorted({k for s in sync_items for k in s.get("op_breakdown_ms", {})})
            op_medians = {
                cat: statistics.median(
                    [s.get("op_breakdown_ms", {}).get(cat, 0.0) for s in sync_items]
                )
                for cat in categories
            }
            sync_forward_median_ms = statistics.median([s["forward_total_ms"] for s in sync_items])
            categorized_sum = sum(op_medians.values())
            other_ms = max(0.0, sync_forward_median_ms - categorized_sum)
            op_medians["other_forward_glue"] = other_ms
            op_breakdown = amdahl_breakdown(max(sync_forward_median_ms, 1e-6), op_medians)
            op_calls = {
                cat: int(
                    statistics.median([s.get("op_call_counts", {}).get(cat, 0) for s in sync_items])
                )
                for cat in categories
            }

        summary[phase] = {
            "num_async_steps": len(async_items),
            "num_sync_op_steps": len(sync_items),
            "median_step_ms": round(median_total_ms, 4),
            "mean_step_ms": round(mean_total_ms, 4),
            "min_step_ms": round(min(total_vals), 4),
            "max_step_ms": round(max(total_vals), 4),
            "median_tokens_per_step": median_tokens,
            "throughput_tokens_per_sec": round(tokens_per_sec, 2),
            "forward_host_enqueue_ratio_pct": round(host_enqueue_ratio_pct, 2),
            "stage_amdahl_breakdown": amdahl_breakdown(median_total_ms, stage_medians),
            "roofline": roofline,
            "sync_forward_median_ms": (
                round(sync_forward_median_ms, 4) if sync_forward_median_ms is not None else None
            ),
            "operator_amdahl_breakdown": op_breakdown,
            "operator_call_counts": op_calls,
        }
    return summary


def recommend_bottleneck_actions(phase_summary: dict[str, Any]) -> list[str]:
    """Generate concrete, data-driven next engineering actions from measured numbers."""
    actions: list[str] = []
    decode = phase_summary.get("decode")
    if decode:
        roof = decode["roofline"]
        eff = roof["roofline_efficiency_pct"]
        host_ratio = decode["forward_host_enqueue_ratio_pct"]
        stages = {row["component"]: row["share_pct"] for row in decode["stage_amdahl_breakdown"]}

        if roof["regime"] == "memory_bound":
            if eff < 30.0 and host_ratio > 60.0:
                actions.append(
                    f"Decode 处于 memory-bound 且 Roofline 利用率仅 {eff:.1f}%、"
                    f"CPU host enqueue 占比 {host_ratio:.1f}%：当前受 Python/PyTorch/MPS 逐算子派发"
                    "（Host-Launch-Bound）严重拖累，优先减少每步派发与同步开销（图编译/批编码、合并小算子）。"
                )
            elif eff < 50.0:
                actions.append(
                    f"Decode 处于 memory-bound，Roofline 带宽利用率 {eff:.1f}%（最高物理可挖 "
                    f"{roof['max_fixed_work_speedup']:.1f}x）：优先消除非计算阶段开销并压缩权重访存。"
                )
            else:
                actions.append(
                    f"Decode 已接近内存带宽屋顶线（利用率 {eff:.1f}%）：纯算子微调空间仅剩 "
                    f"{roof['max_fixed_work_speedup']:.2f}x，必须通过 W4A16/W8A16 原生量化、"
                    "Speculative Decoding 或增大 batch（Continuous Batching）突破物理带宽墙。"
                )
        if stages.get("logits_and_sample", 0.0) >= 15.0:
            actions.append(
                f"Decode 中 logits_and_sample 占总耗时 {stages['logits_and_sample']:.1f}%："
                "检查采样期 CPU/MPS 往返同步（如 metadata 张量构造与 .cpu().tolist()）。"
            )
        if stages.get("output_and_payload", 0.0) >= 15.0:
            actions.append(
                f"Decode 中 output_and_payload 占总耗时 {stages['output_and_payload']:.1f}%："
                "检查每步 hidden_states.cpu() 拷贝、_validate_payload 与 SHM 封装是否可按需关闭或异步化。"
            )

    prefill = phase_summary.get("prefill")
    if prefill:
        roof = prefill["roofline"]
        actions.append(
            f"Prefill（中位 {prefill['median_step_ms']:.2f} ms，{prefill['throughput_tokens_per_sec']:.1f} tok/s，"
            f"算术强度 {roof['arithmetic_intensity_flops_per_byte']:.1f} FLOPs/B，{roof['regime']}）："
            "对共享长条件前缀的工作负载，解锁 Prefix Caching 可直接跳过重复 Prefill。"
        )
    return actions


def _classify_module_name(cls_name: str) -> str | None:
    lower = cls_name.lower()
    if "lmhead" in lower or "linear" in lower:
        return "linear_gemm"
    if "attention" in lower:
        return "attention"
    if "norm" in lower:
        return "normalization"
    if any(token in lower for token in ("silu", "gelu", "relu", "swiglu", "act")):
        return "activation"
    if "rotary" in lower or "rope" in lower:
        return "rotary"
    if "embed" in lower:
        return "embedding"
    return None


def _iter_primitive_modules(root) -> list[tuple[str, Any, str]]:
    """Return non-overlapping primitive modules and their operator category."""
    results: list[tuple[str, Any, str]] = []

    def visit(prefix: str, module) -> bool:
        children = list(module.named_children())
        child_matched = False
        for child_name, child in children:
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if visit(full_name, child):
                child_matched = True
        if child_matched:
            return True
        category = _classify_module_name(type(module).__name__)
        if category is not None:
            results.append((prefix, module, category))
            return True
        return False

    visit("", root)
    return results


def inspect_model_geometry(model, vllm_config=None) -> ModelGeometry:
    """Generically extract parameter bytes, linear MACs, and attention KV geometry."""
    import torch

    total_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    linear_weight_bytes = 0
    linear_macs_per_token = 0
    lm_head_weight_bytes = 0
    lm_head_macs_per_seq = 0
    attn_layers = 0
    num_heads = 0
    num_kv_heads = 0
    head_dim = 0
    kv_dtype_bytes = 2

    for name, module, category in _iter_primitive_modules(model):
        if category == "linear_gemm":
            weight = getattr(module, "weight", None)
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                continue
            out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
            bias = getattr(module, "bias", None)
            bias_bytes = bias.numel() * bias.element_size() if isinstance(bias, torch.Tensor) else 0
            w_bytes = weight.numel() * weight.element_size() + bias_bytes
            is_lm_head = "lmhead" in type(module).__name__.lower() or name.endswith("lm_head")
            if is_lm_head:
                lm_head_weight_bytes += w_bytes
                lm_head_macs_per_seq += in_features * out_features
            else:
                linear_weight_bytes += w_bytes
                linear_macs_per_token += in_features * out_features
        elif category == "attention":
            attn_layers += 1
            if num_heads == 0:
                num_heads = int(getattr(module, "num_heads", 0) or 0)
                num_kv_heads = int(getattr(module, "num_kv_heads", 0) or num_heads)
                head_dim = int(
                    getattr(module, "head_size", 0) or getattr(module, "head_dim", 0) or 0
                )
                kv_cache = getattr(module, "kv_cache", None)
                if isinstance(kv_cache, torch.Tensor):
                    kv_dtype_bytes = kv_cache.element_size()

    if vllm_config is not None:
        static_ctx = getattr(vllm_config.compilation_config, "static_forward_context", {}) or {}
        if attn_layers == 0 and static_ctx:
            attn_layers = len(static_ctx)
        for layer in static_ctx.values():
            if num_heads == 0:
                num_heads = int(getattr(layer, "num_heads", 0) or 0)
                num_kv_heads = int(getattr(layer, "num_kv_heads", 0) or num_heads)
                head_dim = int(getattr(layer, "head_size", 0) or 0)
            kv_cache = getattr(layer, "kv_cache", None)
            if isinstance(kv_cache, torch.Tensor):
                kv_dtype_bytes = kv_cache.element_size()
                break
        if num_heads == 0:
            hf_cfg = getattr(vllm_config.model_config, "hf_text_config", None) or getattr(
                vllm_config.model_config, "hf_config", None
            )
            if hf_cfg is not None:
                attn_layers = attn_layers or int(getattr(hf_cfg, "num_hidden_layers", 0) or 0)
                num_heads = int(getattr(hf_cfg, "num_attention_heads", 0) or 0)
                num_kv_heads = int(getattr(hf_cfg, "num_key_value_heads", num_heads) or num_heads)
                head_dim = int(
                    getattr(hf_cfg, "head_dim", 0)
                    or (int(getattr(hf_cfg, "hidden_size", 0) or 0) // max(1, num_heads))
                )
        dtype = getattr(vllm_config.model_config, "dtype", None)
        if isinstance(dtype, torch.dtype):
            kv_dtype_bytes = torch.empty((), dtype=dtype).element_size()

    return ModelGeometry(
        total_param_bytes=total_param_bytes,
        linear_weight_bytes=linear_weight_bytes,
        linear_macs_per_token=linear_macs_per_token,
        lm_head_weight_bytes=lm_head_weight_bytes,
        lm_head_macs_per_seq=lm_head_macs_per_seq,
        num_layers=attn_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_dtype_bytes=kv_dtype_bytes,
    )


def _sync_device(device) -> None:
    import torch

    if getattr(device, "type", None) == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


class NativeStepProfiler:
    """Reversible step-level and operator-level profiler for MetalNativeModelRunner."""

    def __init__(self, runner, *, sync_ops: bool = False):
        self.runner = runner
        self.sync_ops = bool(sync_ops)
        self.steps: list[dict[str, Any]] = []
        self._attached = False
        self._handles: list[Any] = []
        self._orig_execute = None
        self._orig_update_states = None
        self._orig_model_forward = None
        self._orig_compute_logits = None
        self._orig_sampler_forward = None
        self._orig_output = None
        self._current_step: dict[str, Any] | None = None
        self._op_starts: dict[int, float] = {}
        self.geometry = inspect_model_geometry(runner.model, runner.vllm_config)

    def attach(self) -> NativeStepProfiler:
        if self._attached:
            return self
        runner = self.runner
        model = runner.model

        self._orig_execute = runner._execute_model_step
        self._orig_update_states = runner._update_states
        self._orig_model_forward = model.forward
        self._orig_compute_logits = getattr(model, "compute_logits", None)
        self._orig_sampler_forward = getattr(runner.sampler, "forward", None)
        self._orig_output = runner._output

        def wrapped_update_states(scheduler_output):
            step = self._current_step
            if step is None:
                return self._orig_update_states(scheduler_output)
            t0 = perf_counter()
            try:
                return self._orig_update_states(scheduler_output)
            finally:
                step["state_update_ms"] += (perf_counter() - t0) * 1000.0

        @wraps(self._orig_model_forward)
        def wrapped_model_forward(*args, **kwargs):
            step = self._current_step
            if step is None:
                return self._orig_model_forward(*args, **kwargs)
            t0 = perf_counter()
            out = self._orig_model_forward(*args, **kwargs)
            t1 = perf_counter()
            _sync_device(runner.device)
            t2 = perf_counter()
            step["forward_host_enqueue_ms"] += (t1 - t0) * 1000.0
            step["forward_gpu_drain_ms"] += (t2 - t1) * 1000.0
            step["forward_total_ms"] += (t2 - t0) * 1000.0
            return out

        if self._orig_compute_logits is not None:

            @wraps(self._orig_compute_logits)
            def wrapped_compute_logits(*args, **kwargs):
                step = self._current_step
                if step is None:
                    return self._orig_compute_logits(*args, **kwargs)
                t0 = perf_counter()
                try:
                    return self._orig_compute_logits(*args, **kwargs)
                finally:
                    _sync_device(runner.device)
                    step["logits_and_sample_ms"] += (perf_counter() - t0) * 1000.0

        if self._orig_sampler_forward is not None:

            @wraps(self._orig_sampler_forward)
            def wrapped_sampler_forward(*args, **kwargs):
                step = self._current_step
                if step is None:
                    return self._orig_sampler_forward(*args, **kwargs)
                t0 = perf_counter()
                try:
                    return self._orig_sampler_forward(*args, **kwargs)
                finally:
                    _sync_device(runner.device)
                    step["logits_and_sample_ms"] += (perf_counter() - t0) * 1000.0

        def wrapped_output(*args, **kwargs):
            step = self._current_step
            if step is None:
                return self._orig_output(*args, **kwargs)
            t0 = perf_counter()
            try:
                return self._orig_output(*args, **kwargs)
            finally:
                step["output_and_payload_ms"] += (perf_counter() - t0) * 1000.0

        def wrapped_execute(scheduler_output):
            ids = [rid for rid, count in scheduler_output.num_scheduled_tokens.items() if count > 0]
            if not ids:
                return self._orig_execute(scheduler_output)
            _sync_device(runner.device)
            step: dict[str, Any] = {
                "step_index": len(self.steps),
                "sync_ops": self.sync_ops,
                "state_update_ms": 0.0,
                "forward_host_enqueue_ms": 0.0,
                "forward_gpu_drain_ms": 0.0,
                "forward_total_ms": 0.0,
                "logits_and_sample_ms": 0.0,
                "output_and_payload_ms": 0.0,
                "op_breakdown_ms": {},
                "op_call_counts": {},
            }
            self._current_step = step
            self._op_starts.clear()
            t0 = perf_counter()
            try:
                result = self._orig_execute(scheduler_output)
            finally:
                _sync_device(runner.device)
                total_ms = (perf_counter() - t0) * 1000.0
                self._current_step = None
            query_lens = [int(scheduler_output.num_scheduled_tokens[rid]) for rid in ids]
            seq_lens = []
            for rid, q_len in zip(ids, query_lens, strict=True):
                state = runner.requests.get(rid)
                computed = state.num_computed_tokens if state is not None else 0
                seq_lens.append(computed + q_len)
            if all(q == 1 and s > 1 for q, s in zip(query_lens, seq_lens, strict=True)):
                phase = "decode"
            elif all(q == s for q, s in zip(query_lens, seq_lens, strict=True)):
                phase = "prefill"
            else:
                phase = "mixed"
            accounted = (
                step["state_update_ms"]
                + step["forward_total_ms"]
                + step["logits_and_sample_ms"]
                + step["output_and_payload_ms"]
            )
            step["phase"] = phase
            step["batch_size"] = len(ids)
            step["num_tokens"] = sum(query_lens)
            step["query_lens"] = query_lens
            step["seq_lens"] = seq_lens
            step["total_step_ms"] = total_ms
            step["input_prep_and_overhead_ms"] = max(0.0, total_ms - accounted)
            self.steps.append(step)
            return result

        runner._execute_model_step = wrapped_execute
        runner._update_states = wrapped_update_states
        model.forward = wrapped_model_forward
        if self._orig_compute_logits is not None:
            model.compute_logits = wrapped_compute_logits
        if self._orig_sampler_forward is not None:
            runner.sampler.forward = wrapped_sampler_forward
        runner._output = wrapped_output

        self._install_op_hooks()
        self._attached = True
        return self

    def _install_op_hooks(self) -> None:
        self._remove_op_hooks()
        if not self.sync_ops:
            return
        device = self.runner.device
        for _, module, category in _iter_primitive_modules(self.runner.model):
            mod_id = id(module)

            def pre_hook(_mod, _inputs, *, _mod_id=mod_id):
                if self._current_step is None:
                    return
                _sync_device(device)
                self._op_starts[_mod_id] = perf_counter()

            def post_hook(_mod, _inputs, _output, *, _mod_id=mod_id, _cat=category):
                step = self._current_step
                if step is None:
                    return
                start = self._op_starts.pop(_mod_id, None)
                if start is None:
                    return
                _sync_device(device)
                elapsed_ms = (perf_counter() - start) * 1000.0
                step["op_breakdown_ms"][_cat] = step["op_breakdown_ms"].get(_cat, 0.0) + elapsed_ms
                step["op_call_counts"][_cat] = step["op_call_counts"].get(_cat, 0) + 1

            self._handles.append(module.register_forward_pre_hook(pre_hook))
            self._handles.append(module.register_forward_hook(post_hook))

    def _remove_op_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._op_starts.clear()

    def set_sync_ops(self, enabled: bool) -> None:
        self.sync_ops = bool(enabled)
        if self._attached:
            self._install_op_hooks()

    def reset(self) -> None:
        self.steps.clear()

    def snapshot(self) -> dict[str, Any]:
        return {
            "geometry": self.geometry.to_dict(),
            "steps": list(self.steps),
        }

    def detach(self) -> None:
        if not self._attached:
            return
        self._remove_op_hooks()
        runner = self.runner
        runner._execute_model_step = self._orig_execute
        runner._update_states = self._orig_update_states
        runner.model.forward = self._orig_model_forward
        if self._orig_compute_logits is not None:
            runner.model.compute_logits = self._orig_compute_logits
        if self._orig_sampler_forward is not None:
            runner.sampler.forward = self._orig_sampler_forward
        runner._output = self._orig_output
        self._attached = False


class NativeProfilerWorkerExtension:
    """Worker extension mixin exposing NativeStepProfiler over collective_rpc."""

    def profiler_attach(self, sync_ops: bool = False) -> dict[str, Any]:
        profiler = getattr(self, "_native_step_profiler", None)
        if profiler is not None:
            profiler.detach()
        profiler = NativeStepProfiler(self.model_runner, sync_ops=sync_ops).attach()
        self._native_step_profiler = profiler
        return profiler.geometry.to_dict()

    def profiler_set_sync_ops(self, sync_ops: bool) -> None:
        profiler = getattr(self, "_native_step_profiler", None)
        if profiler is None:
            raise RuntimeError("profiler is not attached")
        profiler.set_sync_ops(sync_ops)

    def profiler_reset(self) -> None:
        profiler = getattr(self, "_native_step_profiler", None)
        if profiler is not None:
            profiler.reset()

    def profiler_snapshot(self) -> dict[str, Any]:
        profiler = getattr(self, "_native_step_profiler", None)
        if profiler is None:
            raise RuntimeError("profiler is not attached")
        return profiler.snapshot()

    def profiler_detach(self) -> None:
        profiler = getattr(self, "_native_step_profiler", None)
        if profiler is not None:
            profiler.detach()
            self._native_step_profiler = None
