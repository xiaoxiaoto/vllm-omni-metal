# SPDX-License-Identifier: Apache-2.0
"""Unit and optional MPS tests for Torch-stream AOT affine group64 quantized matmul."""

from __future__ import annotations

import pytest

from vllm_omni_metal.ops import aot_kernels


def test_supports_quantized_matmul_rejects_invalid_inputs():
    torch = pytest.importorskip("torch")
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    w = torch.zeros(16, 8, dtype=torch.int32)
    s = torch.ones(16, 1, dtype=torch.bfloat16)
    o = torch.zeros(16, 1, dtype=torch.bfloat16)

    # CPU tensors must never match MPS AOT path.
    assert not aot_kernels.supports_quantized_matmul(x, w, s, o, bits=4)
    # Invalid bit-width rejected.
    assert not aot_kernels.supports_quantized_matmul(x, w, s, o, bits=3)
    with pytest.raises(ValueError, match="unsupported quantized_matmul"):
        aot_kernels.quantized_matmul(x, w, s, o, bits=4)


def test_quantized_matmul_source_packaged():
    assert aot_kernels._QUANT_SOURCE.is_file()
    source = aot_kernels._QUANT_SOURCE.read_text(encoding="utf-8")
    assert "qmv_affine_w4_g64" in source
    assert "qmv_affine_w8_g64" in source
    assert "qmm_affine_w4_g64" in source
    assert "qmm_affine_w8_g64" in source
    assert "qmm_large_affine_w4_g64" in source
    assert "qmm_large_affine_w8_g64" in source


@pytest.mark.integration
def test_aot_quantized_linear_matches_mlx_reference_on_mps():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if not aot_kernels.has_quantized_matmul(torch.bfloat16):
        pytest.skip("AOT quantized_matmul metallib not built")

    import mlx.core as mx
    from vllm_metal.tensor_bridge import mlx_to_torch, torch_to_mlx

    from vllm_omni_metal.quantization.linear import QuantizedLinear

    torch.manual_seed(7)
    device = torch.device("mps")
    for bits in (4, 8):
        with torch.inference_mode():
            linear = torch.nn.Linear(128, 37, bias=True, device=device, dtype=torch.bfloat16)
            x = torch.randn(3, 128, device=device, dtype=torch.bfloat16)
            q_mod = QuantizedLinear.from_linear(linear, bits=bits)
            assert q_mod._aot_backend is True
            actual = q_mod(x)

            qw, scales, offsets = mx.quantize(
                torch_to_mlx(linear.weight), group_size=64, bits=bits, mode="affine"
            )
            ref = mx.quantized_matmul(
                torch_to_mlx(x),
                qw,
                scales,
                offsets,
                transpose=True,
                group_size=64,
                bits=bits,
                mode="affine",
            ) + torch_to_mlx(linear.bias)
            mx.eval(ref)
            expected = mlx_to_torch(ref, device)
            diff = (actual.float() - expected.float()).abs()
            rel_l2 = float((diff.norm() / expected.float().norm().clamp_min(1e-6)).item())
            assert rel_l2 < 5e-3
