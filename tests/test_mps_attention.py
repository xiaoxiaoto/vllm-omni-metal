# SPDX-License-Identifier: Apache-2.0
"""Optional upstream Torch-stream launcher, without runtime compilation."""

import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_omni_metal.ops import mps_attention


def test_missing_artifact_does_not_compile_import_or_create_cache(tmp_path, monkeypatch):
    path = tmp_path / "not-created" / "native.so"
    monkeypatch.setattr(mps_attention, "_artifact_path", lambda: path)
    mps_attention.get_mps_ops.cache_clear()
    try:
        assert mps_attention.get_mps_ops() is None
        assert not path.parent.exists()
    finally:
        mps_attention.get_mps_ops.cache_clear()


@pytest.mark.parametrize("case", ["symlink", "public_directory", "public_binary"])
def test_native_artifact_rejects_unsafe_cache(tmp_path, monkeypatch, case):
    directory = tmp_path / "private"
    directory.mkdir(mode=0o700)
    path = directory / "native.so"
    path.write_bytes(b"not executable")
    if case == "symlink":
        original = directory / "original.so"
        path.rename(original)
        path.symlink_to(original)
    elif case == "public_directory":
        directory.chmod(0o755)
    else:
        path.chmod(0o666)
    monkeypatch.setattr(mps_attention, "_artifact_path", lambda: path)
    mps_attention.get_mps_ops.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="private|unsafe"):
            mps_attention.get_mps_ops()
    finally:
        mps_attention.get_mps_ops.cache_clear()


@pytest.mark.parametrize("available,disk", [(2 * 1024**3, 1024**3), (8 * 1024**3, 128 * 1024**2)])
def test_build_budget_stops_before_creating_artifacts(tmp_path, monkeypatch, available, disk):
    path = tmp_path / "absent" / "native.so"
    monkeypatch.setattr(mps_attention, "_artifact_path", lambda: path)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=available))
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=disk))
    with pytest.raises(RuntimeError, match="budget|headroom"):
        mps_attention.build_mps_launcher()
    assert not path.parent.exists()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bridge_keeps_absent_native_provider_for_all_dtypes(monkeypatch, dtype):
    from vllm_omni_metal.native.attention import MetalAttentionMetadata
    from vllm_omni_metal.ops import metal_attention

    calls = []
    monkeypatch.setattr(mps_attention, "get_mps_ops", lambda: calls.append("lookup") or None)
    # A missing mlx proves fallback selection before any kernel or cache write.
    monkeypatch.setitem(__import__("sys").modules, "mlx.core", None)
    q = torch.empty(1, 4, 64, dtype=dtype)
    k = torch.empty(1, 2, 64, dtype=dtype)
    cache = torch.empty(2, 2, 16, 2, 64, dtype=dtype)
    meta = MetalAttentionMetadata([0, 1], [1], [[0]])
    with pytest.raises(ModuleNotFoundError):
        metal_attention.paged_attention(q, k, k, cache, meta, 0.125, None)
    assert calls == ["lookup"]


def test_unrelated_shader_and_notice_do_not_invalidate_host_artifact(tmp_path, monkeypatch):
    native = tmp_path / "native"
    shutil.copytree(mps_attention._NATIVE, native)
    monkeypatch.setattr(mps_attention, "_NATIVE", native)
    original = mps_attention._artifact_path()
    (native / "elementwise.metal").write_text("unrelated shader change")
    (native / "THIRD_PARTY_NOTICES.md").write_text("unrelated notice change")
    assert mps_attention._artifact_path() == original


def test_cache_identity_changes_with_torch_version(monkeypatch):
    original = mps_attention._artifact_path()
    monkeypatch.setattr(torch, "__version__", "different-abi-version")
    assert mps_attention._artifact_path() != original


def test_strides_over_int32_fail_before_native_cache_write(monkeypatch):
    from vllm_omni_metal.native.attention import MetalAttentionMetadata
    from vllm_omni_metal.ops import metal_attention

    class ForbiddenLauncher:
        def forward(self, *args):
            raise AssertionError("bad strides must fail before KV writes")

    class MetadataOnlyCache:
        shape = (2, 1, 16, 2, 64)

        def stride(self, dim):
            return 2**31 if dim == 1 else 64

    monkeypatch.setattr(mps_attention, "get_mps_ops", lambda: ForbiddenLauncher())
    q = torch.empty(1, 4, 64, dtype=torch.float16)
    k = torch.empty(1, 2, 64, dtype=q.dtype)
    meta = MetalAttentionMetadata([0, 1], [1], [[0]])
    with pytest.raises(ValueError, match="int32"):
        metal_attention.paged_attention(q, k, k, MetadataOnlyCache(), meta, 0.125, None)


MPS = pytest.mark.skipif(
    os.getenv("VLLM_OMNI_METAL_INTEGRATION") != "1" or not torch.backends.mps.is_available(),
    reason="requires explicit MPS integration opt-in",
)


@pytest.mark.integration
@MPS
def test_matching_native_artifact_is_available():
    if mps_attention.get_mps_ops() is None:
        pytest.skip("optional launcher has not been explicitly built")


@pytest.mark.integration
@MPS
def test_prefill_does_not_apply_split_scratch_budget():
    native = mps_attention.get_mps_ops()
    if native is None:
        pytest.skip("optional launcher has not been explicitly built")
    # max_seq_len is a dispatch upper bound; actual data uses only two tokens.
    # Its hypothetical split workspace exceeds the budget, but prefill does not
    # allocate one. Keep the physical cache tiny and test the real launcher.
    q = torch.ones((2, 128, 64), device="mps", dtype=torch.float16)
    k = torch.ones((2, 1, 64), device="mps", dtype=q.dtype)
    v = torch.full_like(k, 3)
    kc = torch.zeros((1, 16, 1, 64), device="mps", dtype=q.dtype)
    vc = torch.zeros_like(kc)
    slots = torch.tensor([0, 1], device="mps", dtype=torch.int64)
    blocks = torch.tensor([[0]], device="mps", dtype=torch.int32)
    lengths = torch.tensor([2], device="mps", dtype=torch.int32)
    cu = torch.tensor([0, 2], device="mps", dtype=torch.int32)
    out = torch.empty_like(q)
    native.forward(q, k, v, kc, vc, slots, blocks, lengths, cu, out, 5_000_000, 0.125, -1, 0.0, 1)
    torch.testing.assert_close(out.cpu(), torch.full(q.shape, 3, dtype=q.dtype))


@pytest.mark.integration
@MPS
def test_split_scratch_budget_rejects_before_kv_write():
    native = mps_attention.get_mps_ops()
    if native is None:
        pytest.skip("optional launcher has not been explicitly built")
    q = torch.ones((1, 1, 512), device="mps", dtype=torch.float16)
    k = torch.ones_like(q)
    kc = torch.zeros((1, 16, 1, 512), device="mps", dtype=q.dtype)
    vc = torch.zeros_like(kc)
    slots = torch.tensor([0], device="mps", dtype=torch.int64)
    blocks = torch.tensor([[0]], device="mps", dtype=torch.int32)
    lengths = torch.tensor([1], device="mps", dtype=torch.int32)
    cu = torch.tensor([0, 1], device="mps", dtype=torch.int32)
    out = torch.empty_like(q)
    with pytest.raises(RuntimeError, match="scratch exceeds"):
        native.forward(
            q, k, k, kc, vc, slots, blocks, lengths, cu, out, 200_000_000, 0.125, -1, 0.0, 1
        )
    assert torch.count_nonzero(kc).item() == 0
    assert torch.count_nonzero(vc).item() == 0


@pytest.mark.integration
@MPS
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_fresh_native_route_without_mlx_synchronize_or_runtime_build(dtype):
    if mps_attention.get_mps_ops() is None:
        pytest.skip("optional launcher has not been explicitly built")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['mlx'] = None
sys.modules['mlx.core'] = None
import torch
from vllm_omni_metal.ops import mps_attention
from vllm_omni_metal.native.attention import MetalAttentionImpl, MetalAttentionMetadata
assert mps_attention.get_mps_ops() is not None
def forbidden(*args, **kwargs):
    raise AssertionError('native attention must not synchronize or compile')
mps_attention.build_mps_launcher = forbidden
torch.mps.synchronize = forbidden
heads, kv_heads, dim = 4, 2, 64
impl = MetalAttentionImpl(heads, dim, dim**-0.5, kv_heads)
cache = torch.empty(2, 4, 16, kv_heads, dim, dtype=torch.bfloat16, device='mps')
outputs = []
for step in range(4):
    # No CPU read between Torch producers, cache scatter, attention, and consumer.
    x = torch.ones(2, heads, dim, device='mps', dtype=torch.bfloat16) * (step + 1)
    q = x * 0.1
    k = x[:, :kv_heads].contiguous()
    v = torch.full_like(k, 3.0)
    meta = MetalAttentionMetadata([0, 1, 2], [step+1, step+1], [[1], [3]])
    actual = impl.forward(None, q, k, v, cache, meta)
    outputs.append(actual * 2)
for result in outputs:
    # FP32 paged softmax retains its existing FP64-reference tolerance, not bitwise reduction.
    tolerance = 2e-5 if result.dtype == torch.float32 else 0
    torch.testing.assert_close(result.cpu(), torch.full(result.shape, 6.0, dtype=result.dtype), atol=tolerance, rtol=tolerance)
assert sys.modules['mlx'] is None and sys.modules['mlx.core'] is None
""".replace("torch.bfloat16", f"torch.{dtype}"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.integration
@MPS
@pytest.mark.parametrize("flattened", [False, True])
def test_native_writes_caller_output_without_result_copy(flattened, monkeypatch):
    from vllm_omni_metal.native.attention import MetalAttentionImpl, MetalAttentionMetadata

    if mps_attention.get_mps_ops() is None:
        pytest.skip("optional launcher has not been explicitly built")
    impl = MetalAttentionImpl(4, 64, 0.125, 2)
    shape = (2, 256) if flattened else (2, 4, 64)
    q = torch.ones(shape, device="mps")
    k = torch.ones(2, 2, 64, device="mps")
    v = torch.arange(256, dtype=torch.float32, device="mps").view(2, 2, 64)
    cache = torch.zeros(2, 4, 16, 2, 64, device="mps")
    backing = torch.full((q.numel() + 16,), -99.0, device="mps")
    output = backing[8:-8].view(shape)
    meta = MetalAttentionMetadata([0, 1, 2], [1, 1], [[1], [3]])

    def forbidden(*args, **kwargs):
        raise AssertionError("contiguous native output must not use result.copy_")

    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "copy_", forbidden)
        actual = impl.forward(None, q, k, v, cache, meta, output=output)
    assert actual is output
    expected = v.repeat_interleave(2, dim=1).reshape(shape)
    torch.testing.assert_close(actual, expected)
    assert (backing[:8] == -99).all() and (backing[-8:] == -99).all()


@pytest.mark.integration
@MPS
@pytest.mark.parametrize("case", ["alias_q", "alias_cache", "expanded", "shape", "dtype", "device"])
def test_launcher_rejects_invalid_output_before_scatter(case):
    native = mps_attention.get_mps_ops()
    if native is None:
        pytest.skip("optional launcher has not been explicitly built")
    q = torch.ones(1, 4, 64, device="mps")
    k = torch.ones(1, 2, 64, device="mps")
    cache = torch.zeros(2, 2, 16, 2, 64, device="mps")
    if case == "alias_q":
        output = q
    elif case == "alias_cache":
        output = cache.flatten()[: q.numel()].view_as(q)
    elif case == "expanded":
        output = torch.empty(1, 1, 64, device="mps").expand_as(q)
    elif case == "shape":
        output = torch.empty(1, 3, 64, device="mps")
    elif case == "dtype":
        output = torch.empty_like(q, dtype=torch.float16)
    else:
        output = torch.empty_like(q, device="cpu")
    with pytest.raises(RuntimeError):
        native.forward(
            q,
            k,
            k,
            cache[0],
            cache[1],
            torch.tensor([0], dtype=torch.int64, device="mps"),
            torch.tensor([[0]], dtype=torch.int32, device="mps"),
            torch.tensor([1], dtype=torch.int32, device="mps"),
            torch.tensor([0, 1], dtype=torch.int32, device="mps"),
            output,
            1,
            0.125,
            -1,
            0.0,
            1,
        )
    assert torch.count_nonzero(cache).item() == 0
