# SPDX-License-Identifier: Apache-2.0
"""Reuse vllm-metal's published paged kernels, not a second implementation."""


def supports_paged_attention(query, cache):
    return (
        query.device.type == "mps"
        and query.shape[-1] in (64, 96, 128, 256, 512)
        and cache.shape[2] in (8, 16, 32)
        and cache.stride(4) == 1
        and cache.stride(3) == cache.shape[4]
        and cache.stride(2) == cache.shape[3] * cache.shape[4]
    )


def validate_output(output, query, key, value, cache):
    """Reject unsafe destinations before either launcher can mutate shared KV."""
    import torch

    if output is None:
        return
    if (
        output.shape != query.shape
        or output.dtype != query.dtype
        or output.device != query.device
        or output.layout != torch.strided
        or output.requires_grad
        or output.is_conj()
        or output.is_neg()
    ):
        raise ValueError("output shape/device/dtype/layout must match query without autograd")
    span = 1
    for stride, size in sorted(zip(output.stride(), output.shape, strict=True)):
        if size > 1:
            if stride < span:
                raise ValueError("output strides must not overlap")
            span += (size - 1) * stride
    # Conservative storage alias rejection also covers strided/padded KV views.
    if any(torch._C._overlaps(output, tensor) for tensor in (query, key, value, cache)):
        raise ValueError("output must not share storage with Q/K/V or KV cache")


def paged_attention(query, key, value, cache, metadata, scale, sliding_window, output=None):
    """The caller validates shapes, dtype, strides and the whole batch before cache writes."""
    rows, heads, head_size = query.shape
    max_length = max(metadata.seq_lens)
    import torch

    native = None
    if query.dtype in (torch.float32, torch.float16, torch.bfloat16):
        from vllm_omni_metal.ops.mps_attention import get_mps_ops

        native = get_mps_ops()
    if native is None:
        # MLX may select a smaller GQA partition. Retain its conservative
        # protection; the Torch launcher checks its actual split allocation.
        partitions = (max_length + 255) // 256
        scratch_bytes = rows * heads * partitions * (head_size * query.element_size() + 8)
        if scratch_bytes > 256 * 1024**2:
            raise ValueError("Metal attention scratch estimate exceeds the 256 MiB per-call budget")
    if output is not None:
        validate_output(output, query, key, value, cache)

    block_size = cache.shape[2]
    if native is not None:
        if (
            max(cache.stride(1), cache.stride(3), heads * head_size, key.shape[1] * head_size)
            >= 2**31
        ):
            raise ValueError("Torch-stream attention strides must fit int32")
        # Only a contiguous view is accepted by the shader. Other valid layouts
        # retain the necessary copy, as does the cross-framework bridge below.
        result = (
            output.view_as(query)
            if output is not None and output.is_contiguous()
            else torch.empty_like(query, memory_format=torch.contiguous_format)
        )
        cache_key = (block_size, query.device)
        prepared_cache = getattr(metadata, "_mps_prepared_cache", None)
        prepared = prepared_cache.get(cache_key) if prepared_cache is not None else None
        if prepared is None:
            width = max((length + block_size - 1) // block_size for length in metadata.seq_lens)
            tables = []
            slots = []
            for request, length in enumerate(metadata.seq_lens):
                begin, end = metadata.query_start_loc[request : request + 2]
                pages = (length + block_size - 1) // block_size
                table = metadata.block_tables[request][:pages]
                tables.append(table + [0] * (width - pages))
                slots.extend(
                    table[pos // block_size] * block_size + pos % block_size
                    for pos in range(length - (end - begin), length)
                )
            sequences = len(metadata.seq_lens)
            table_elements = sequences * width
            # One asynchronous transfer for int32 metadata and one for int64 slots,
            # shared across all attention layers in the same KV group for this step.
            packed = torch.tensor(
                [block for table in tables for block in table]
                + metadata.seq_lens
                + metadata.query_start_loc,
                dtype=torch.int32,
            ).to(query.device, non_blocking=True)
            slots_tensor = torch.tensor(slots, dtype=torch.int64).to(
                query.device, non_blocking=True
            )
            prepared = (
                slots_tensor,
                packed[:table_elements].view(sequences, width),
                packed[table_elements : table_elements + sequences],
                packed[table_elements + sequences :],
            )
            if prepared_cache is None:
                try:
                    metadata._mps_prepared_cache = {cache_key: prepared}
                except AttributeError:
                    pass
            else:
                prepared_cache[cache_key] = prepared
        slots_tensor, block_tables_tensor, seq_lens_tensor, query_start_tensor = prepared
        native.forward(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            cache[0],
            cache[1],
            slots_tensor,
            block_tables_tensor,
            seq_lens_tensor,
            query_start_tensor,
            result,
            max_length,
            scale,
            sliding_window if sliding_window is not None else -1,
            0.0,
            1,
        )
        if output is not None:
            if not output.is_contiguous():
                output.copy_(result.reshape_as(output))
            return output
        return result.reshape(rows, -1)

    width = max((length + block_size - 1) // block_size for length in metadata.seq_lens)
    tables = []
    slots = []
    for request, length in enumerate(metadata.seq_lens):
        begin, end = metadata.query_start_loc[request : request + 2]
        pages = (length + block_size - 1) // block_size
        table = metadata.block_tables[request][:pages]
        tables.append(table + [0] * (width - pages))
        slots.extend(
            table[pos // block_size] * block_size + pos % block_size
            for pos in range(length - (end - begin), length)
        )

    import mlx.core as mx
    from vllm_metal.metal import get_ops
    from vllm_metal.tensor_bridge import mlx_to_torch, torch_to_mlx

    ops = get_ops()
    # The upstream bridge waits for Torch writes; mx.eval completes MLX writes before Torch reuse.
    q, k, v, kc, vc = (
        torch_to_mlx(tensor)
        for tensor in (query.contiguous(), key.contiguous(), value.contiguous(), cache[0], cache[1])
    )
    kc, vc = ops.reshape_and_cache(k, v, kc, vc, mx.array(slots, dtype=mx.int64))
    result = ops.paged_attention_primitive(
        q,
        kc,
        vc,
        key.shape[1],
        scale,
        0.0,
        mx.array(tables, dtype=mx.int32),
        mx.array(metadata.seq_lens, dtype=mx.int32),
        mx.array(metadata.query_start_loc, dtype=mx.int32),
        cache.shape[2],
        max_length,
        sliding_window if sliding_window is not None else -1,
    )
    mx.eval(result)
    result = mlx_to_torch(result, query.device).reshape(rows, -1)
    if output is not None:
        output.copy_(result.reshape_as(output))
        return output
    return result
