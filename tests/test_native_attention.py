# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from torch.nn import functional as F

from vllm_omni_metal.native.attention import MetalAttentionImpl, MetalAttentionMetadata


@pytest.mark.parametrize("chunk_sizes", [[7], [2, 3, 2], [5, 1, 1]])
def test_paged_gqa_matches_full_causal_attention(chunk_sizes):
    torch.manual_seed(5)
    q = torch.randn(7, 4, 8)
    k = torch.randn(7, 2, 8)
    v = torch.randn(7, 2, 8)
    impl = MetalAttentionImpl(4, 8, 8**-0.5, 2)
    cache = torch.full((2, 5, 2, 2, 8), float("nan"))
    # Non-contiguous physical blocks; the unused block must not leak into output.
    blocks = [[3, 0, 4, 1]]
    reference = (
        F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
            v.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
            is_causal=True,
        )
        .squeeze(0)
        .transpose(0, 1)
        .reshape(7, -1)
    )
    offset = 0
    for size in chunk_sizes:
        end = offset + size
        metadata = MetalAttentionMetadata([0, size], [end], blocks)
        actual = impl.forward(None, q[offset:end], k[offset:end], v[offset:end], cache, metadata)
        torch.testing.assert_close(actual, reference[offset:end])
        offset = end


def test_requests_do_not_share_kv():
    impl = MetalAttentionImpl(2, 4, 0.5, 1)
    cache = torch.full((2, 4, 2, 1, 4), float("nan"))
    q = torch.randn(2, 2, 4)
    k = torch.randn(2, 1, 4)
    v = torch.randn(2, 1, 4)
    metadata = MetalAttentionMetadata([0, 1, 2], [1, 1], [[0], [3]])
    out = impl.forward(None, q, k, v, cache, metadata)
    torch.testing.assert_close(out[0].view(2, 4), v[0].expand(2, 4))
    torch.testing.assert_close(out[1].view(2, 4), v[1].expand(2, 4))
    # Reusing a physical block for a new request must ignore stale tail positions.
    metadata = MetalAttentionMetadata([0, 1], [1], [[0]])
    new_v = v[:1] + 10
    out = impl.forward(None, q[:1], k[:1], new_v, cache, metadata)
    torch.testing.assert_close(out.view(2, 4), new_v[0].expand(2, 4))


@pytest.mark.parametrize("blocks", [[[9]], [[]], [[-1]]])
def test_bad_block_tables_rejected_before_cache_write(blocks):
    impl = MetalAttentionImpl(2, 4, 0.5, 1)
    cache = torch.zeros(2, 2, 2, 1, 4)
    metadata = MetalAttentionMetadata([0, 1], [1], blocks)
    with pytest.raises(ValueError, match="block"):
        impl.forward(
            None, torch.ones(1, 2, 4), torch.ones(1, 1, 4), torch.ones(1, 1, 4), cache, metadata
        )
    assert not cache.any()


@pytest.mark.parametrize(
    "case",
    ["q_shape", "dtype", "cache_shape", "overlap", "duplicate", "shared", "output", "length"],
)
def test_invalid_attention_inputs_rejected_before_cache_write(case):
    impl = MetalAttentionImpl(2, 4, 0.5, 1)
    q = torch.ones(2, 2, 4)
    k = v = torch.ones(2, 1, 4)
    cache = torch.zeros(2, 4, 2, 1, 4)
    metadata = MetalAttentionMetadata([0, 1, 2], [1, 1], [[0], [3]])
    output = None
    if case == "q_shape":
        q = torch.ones(2, 1, 8)
    elif case == "dtype":
        k = k.half()
    elif case == "cache_shape":
        cache = torch.zeros(2, 4, 2, 2, 4)
    elif case == "overlap":
        cache = cache[:1].expand(2, -1, -1, -1, -1)
    elif case == "duplicate":
        metadata = MetalAttentionMetadata([0, 2], [3], [[0, 0]])
    elif case == "shared":
        metadata.block_tables = [[0], [0]]
    elif case == "output":
        output = torch.empty(2, 2, 3)
    elif case == "length":
        metadata.seq_lens[1] = 2**31
    with pytest.raises(ValueError):
        impl.forward(None, q, k, v, cache, metadata, output=output)
    assert not cache.any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_heads": 0},
        {"num_kv_heads": 0},
        {"head_size": 0},
        {"scale": float("nan")},
        {"sliding_window": 0},
    ],
)
def test_invalid_attention_parameters(kwargs):
    with pytest.raises(ValueError):
        MetalAttentionImpl(
            **({"num_heads": 2, "head_size": 4, "scale": 0.5, "num_kv_heads": 1} | kwargs)
        )


def test_native_scratch_budget_covers_small_gqa_partitions_before_initialization(monkeypatch):
    import sys
    from types import SimpleNamespace

    from vllm_omni_metal.ops import mps_attention
    from vllm_omni_metal.ops.metal_attention import paged_attention

    monkeypatch.setattr(mps_attention, "get_mps_ops", lambda: None)

    monkeypatch.setitem(sys.modules, "mlx", None)
    query = torch.empty(1, 32, 128)
    metadata = SimpleNamespace(seq_lens=[5_000_000])
    with pytest.raises(ValueError, match="256 MiB"):
        paged_attention(query, None, None, None, metadata, 1.0, None)


def test_cpu_and_unsupported_geometry_do_not_select_native_kernels():
    from vllm_omni_metal.ops.metal_attention import supports_paged_attention

    cache = torch.zeros(2, 4, 16, 1, 64)
    assert not supports_paged_attention(torch.ones(1, 2, 64), cache)


@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "device",
        "expanded",
        "strided_overlap",
        "query",
        "key",
        "value",
        "cache",
        "autograd",
    ],
)
def test_invalid_output_never_mutates_kv(case):
    impl = MetalAttentionImpl(2, 4, 0.5, 1)
    q = torch.ones(2, 2, 4)
    k = torch.ones(2, 1, 4)
    v = torch.ones_like(k)
    cache = torch.zeros(2, 4, 2, 1, 4)
    metadata = MetalAttentionMetadata([0, 1, 2], [1, 1], [[0], [3]])
    if case == "dtype":
        output = torch.empty_like(q, dtype=torch.float16)
    elif case == "device":
        output = torch.empty_like(q, device="meta")
    elif case == "expanded":
        output = torch.empty(1, 2, 4).expand_as(q)
    elif case == "strided_overlap":
        output = torch.empty(16).as_strided(q.shape, (1, 4, 1))
    elif case == "query":
        output = q
    elif case in ("key", "value"):
        output = torch.empty_like(q)
        if case == "key":
            k = output[:, :1]
        else:
            v = output[:, :1]
    elif case == "cache":
        output = cache.flatten()[: q.numel()].view_as(q)
    else:
        output = torch.empty_like(q, requires_grad=True)
    with pytest.raises(ValueError, match="output"):
        impl.forward(None, q, k, v, cache, metadata, output=output)
    assert torch.count_nonzero(cache) == 0


def test_shared_readonly_prefix_blocks_allowed_and_written_alias_rejected():
    torch.manual_seed(11)
    impl = MetalAttentionImpl(2, 4, 0.5, 1)
    block_size = 2
    cache = torch.full((2, 6, block_size, 1, 4), float("nan"))

    # Request 0 populates a 2-token prefix in block 0, then 1 suffix token in block 1.
    prefix_q = torch.randn(2, 2, 4)
    prefix_k = torch.randn(2, 1, 4)
    prefix_v = torch.randn(2, 1, 4)
    impl.forward(
        None,
        prefix_q,
        prefix_k,
        prefix_v,
        cache,
        MetalAttentionMetadata([0, 2], [2], [[0]]),
    )

    # Two concurrent requests share read-only prefix block 0 while writing distinct blocks 1 and 2.
    q_suf = torch.randn(2, 2, 4)
    k_suf = torch.randn(2, 1, 4)
    v_suf = torch.randn(2, 1, 4)
    out = impl.forward(
        None,
        q_suf,
        k_suf,
        v_suf,
        cache,
        MetalAttentionMetadata([0, 1, 2], [3, 3], [[0, 1], [0, 2]]),
    )
    for idx in range(2):
        full_k = torch.cat([prefix_k, k_suf[idx : idx + 1]], dim=0)
        full_v = torch.cat([prefix_v, v_suf[idx : idx + 1]], dim=0)
        expected = (
            F.scaled_dot_product_attention(
                q_suf[idx : idx + 1].transpose(0, 1).unsqueeze(0),
                full_k.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
                full_v.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
                scale=0.5,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(-1)
        )
        torch.testing.assert_close(out[idx], expected)

    # Writing to a block another request reads as prefix must still be rejected without mutation.
    before = cache.clone()
    with pytest.raises(ValueError, match="alias"):
        impl.forward(
            None,
            q_suf,
            k_suf,
            v_suf,
            cache,
            MetalAttentionMetadata([0, 1, 2], [3, 2], [[0, 3], [0]]),
        )
    torch.testing.assert_close(cache, before, equal_nan=True)


def test_noncontiguous_output_retains_copy_semantics():
    impl = MetalAttentionImpl(2, 4, 0.5, 1)
    q = torch.ones(2, 2, 4)
    k = torch.ones(2, 1, 4)
    v = torch.arange(8, dtype=torch.float32).view(2, 1, 4)
    cache = torch.zeros(2, 4, 2, 1, 4)
    metadata = MetalAttentionMetadata([0, 1, 2], [1, 1], [[0], [3]])
    backing = torch.full((2, 2, 8), -99.0)
    output = backing[..., ::2]
    actual = impl.forward(None, q, k, v, cache, metadata, output=output)
    assert actual is output
    torch.testing.assert_close(actual, v.expand_as(q))
    assert (backing[..., 1::2] == -99).all()
