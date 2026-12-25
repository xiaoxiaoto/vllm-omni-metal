# SPDX-License-Identifier: Apache-2.0
"""Critical-path & Roofline profiler for native Metal AR workers, without downloads."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import psutil
import torch

from vllm_omni_metal.native.profiler import (
    ModelGeometry,
    detect_hardware_spec,
    recommend_bottleneck_actions,
    summarize_phase_steps,
)


def _parse_batch_sizes(raw: str) -> list[int]:
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if not parts:
        raise ValueError("batch-sizes must not be empty")
    sizes = [int(item) for item in parts]
    if any(size < 1 or size > 8 for size in sizes):
        raise ValueError("each batch size must be in 1..8")
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=["llama", "qwen3"], default="llama")
    parser.add_argument("--model", type=Path, help="Existing local checkpoint; never downloaded")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--batch-sizes", default="1,2,4", help="Comma-separated batch sizes (1..8)")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--intermediate-size", type=int, default=5632)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--peak-bandwidth-gbps", type=float, default=None)
    parser.add_argument("--peak-tflops", type=float, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        parser.error("MPS required; no CPU fallback")
    try:
        batch_sizes = _parse_batch_sizes(args.batch_sizes)
    except ValueError as exc:
        parser.error(str(exc))
    if not (
        1 <= args.prompt_tokens <= 1024
        and 1 <= args.output_tokens <= 128
        and 1 <= args.iterations <= 10
    ):
        parser.error("budget: prompt 1..1024, output 1..128, iterations 1..10")

    weight_bytes = 0
    if args.model is not None:
        args.model = args.model.expanduser().resolve()
        if not args.model.is_dir():
            parser.error("--model must be an existing local checkpoint directory")
        weights = [
            path
            for path in args.model.rglob("*")
            if path.is_file() and path.suffix in (".safetensors", ".bin")
        ]
        if not weights:
            parser.error("local checkpoint has no weight files")
        weight_bytes = sum(path.stat().st_size for path in weights)

    required_bytes = max(6 * 1024**3, 3 * 1024**3 + 2 * weight_bytes)
    available = psutil.virtual_memory().available
    if available < required_bytes:
        parser.error(
            f"available {available / 1024**3:.2f} GiB; requires "
            f"{required_bytes / 1024**3:.2f} GiB including weights and system headroom"
        )

    hardware = detect_hardware_spec(
        peak_bandwidth_gbps=args.peak_bandwidth_gbps,
        peak_fp16_tflops=args.peak_tflops,
    )
    from transformers import (
        AutoConfig,
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )
    from vllm import LLM, SamplingParams

    torch.manual_seed(42)
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    max_seq_len = max(512, args.prompt_tokens + args.output_tokens + 64)
    if args.model is None:
        config_cls, model_cls = {
            "llama": (LlamaConfig, LlamaForCausalLM),
            "qwen3": (Qwen3Config, Qwen3ForCausalLM),
        }[args.architecture]
        config = config_cls(
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_hidden_layers=args.num_layers,
            num_attention_heads=args.num_heads,
            num_key_value_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            max_position_embeddings=max_seq_len,
            bos_token_id=1,
            eos_token_id=2,
        )
    else:
        config = AutoConfig.from_pretrained(args.model, local_files_only=True)

    max_batch = max(batch_sizes)
    params = SamplingParams(
        temperature=0, max_tokens=args.output_tokens, ignore_eos=True, detokenize=False
    )
    available_before_gib = psutil.virtual_memory().available / 1024**3
    directory_context = (
        tempfile.TemporaryDirectory(prefix="omni-metal-profile-")
        if args.model is None
        else nullcontext(str(args.model))
    )
    parameter_count = None
    batch_reports: dict[str, dict] = {}
    geometry_dict: dict | None = None

    with directory_context as directory:
        if args.model is None:
            model = model_cls(config).to(torch_dtype).eval()
            parameter_count = sum(p.numel() for p in model.parameters())
            model.save_pretrained(directory)
            del model

        llm = LLM(
            model=str(Path(directory)),
            worker_cls="vllm_omni_metal.native.worker.MetalARWorker",
            worker_extension_cls="vllm_omni_metal.native.profiler.NativeProfilerWorkerExtension",
            distributed_executor_backend="uni",
            dtype=args.dtype,
            enforce_eager=True,
            enable_prefix_caching=False,
            async_scheduling=False,
            skip_tokenizer_init=True,
            max_model_len=max_seq_len,
            max_num_seqs=max_batch,
            max_num_batched_tokens=max(max_seq_len, max_batch * args.prompt_tokens),
            num_gpu_blocks_override=max(128, max_batch * ((max_seq_len + 15) // 16 + 2)),
        )
        attached = False
        try:
            (geometry_dict,) = llm.collective_rpc("profiler_attach", args=(False,), timeout=60)
            attached = True
            geometry = ModelGeometry.from_dict(geometry_dict)

            for batch_size in batch_sizes:
                if psutil.virtual_memory().available < 3 * 1024**3:
                    raise MemoryError("profiler stopped at 3 GiB system headroom")
                vocab_mod = max(16, min(args.vocab_size - 4, 2048))
                prompts = [
                    {
                        "prompt_token_ids": [
                            3 + (i + row * 17) % vocab_mod for i in range(args.prompt_tokens)
                        ]
                    }
                    for row in range(batch_size)
                ]

                # Warmup (discarded)
                llm.collective_rpc("profiler_set_sync_ops", args=(False,), timeout=30)
                llm.collective_rpc("profiler_reset", timeout=30)
                warmup_out = llm.generate(prompts, params, use_tqdm=False)
                reference_tokens = [list(r.outputs[0].token_ids) for r in warmup_out]

                # Pass 1: Unperturbed async wall-clock profiling
                llm.collective_rpc("profiler_reset", timeout=30)
                e2e_samples_ms: list[float] = []
                for _ in range(args.iterations):
                    if psutil.virtual_memory().available < 3 * 1024**3:
                        raise MemoryError("profiler stopped at 3 GiB system headroom")
                    t0 = perf_counter()
                    output = llm.generate(prompts, params, use_tqdm=False)
                    e2e_samples_ms.append((perf_counter() - t0) * 1000.0)
                    tokens = [list(r.outputs[0].token_ids) for r in output]
                    if tokens != reference_tokens:
                        raise AssertionError("async profiling pass changed greedy output")
                (async_snap,) = llm.collective_rpc("profiler_snapshot", timeout=30)

                # Pass 2: Synchronized operator-level attribution
                llm.collective_rpc("profiler_set_sync_ops", args=(True,), timeout=30)
                llm.collective_rpc("profiler_reset", timeout=30)
                sync_out = llm.generate(prompts, params, use_tqdm=False)
                if [list(r.outputs[0].token_ids) for r in sync_out] != reference_tokens:
                    raise AssertionError("sync-op profiling pass changed greedy output")
                (sync_snap,) = llm.collective_rpc("profiler_snapshot", timeout=30)

                combined_steps = async_snap["steps"] + sync_snap["steps"]
                phase_summary = summarize_phase_steps(combined_steps, geometry, hardware)
                e2e_median_ms = statistics.median(e2e_samples_ms)
                total_output_tokens = batch_size * args.output_tokens
                batch_reports[str(batch_size)] = {
                    "batch_size": batch_size,
                    "e2e_median_ms": round(e2e_median_ms, 3),
                    "e2e_samples_ms": [round(v, 3) for v in e2e_samples_ms],
                    "e2e_output_tokens_per_sec": round(
                        total_output_tokens / (e2e_median_ms / 1000.0), 2
                    ),
                    "phases": phase_summary,
                    "recommendations": recommend_bottleneck_actions(phase_summary),
                }
        finally:
            try:
                if attached:
                    llm.collective_rpc("profiler_detach", timeout=30)
            finally:
                llm.llm_engine.engine_core.shutdown()

    report = {
        "architecture": config.architectures[0] if config.architectures else args.architecture,
        "weights": "local_random_not_pretrained" if args.model is None else "local_pretrained",
        "parameter_count": parameter_count,
        "dtype": args.dtype,
        "prompt_tokens_per_request": args.prompt_tokens,
        "output_tokens_per_request": args.output_tokens,
        "iterations": args.iterations,
        "available_gib_before": round(available_before_gib, 3),
        "available_gib_after": round(psutil.virtual_memory().available / 1024**3, 3),
        "hardware": hardware.to_dict(),
        "model_geometry": geometry_dict,
        "batches": batch_reports,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
