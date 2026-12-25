# SPDX-License-Identifier: Apache-2.0
"""Generic Metal AOT kernels; metallibs are built explicitly, never by workers."""

import argparse
import fcntl
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path

import psutil
import torch

from vllm_omni_metal.ops.mps_attention import _check_artifact, _check_private_directory

_SOURCE = Path(__file__).parents[1] / "_native/elementwise.metal"
_QUANT_SOURCE = Path(__file__).parents[1] / "_native/quantized_matmul.metal"
_SCALARS = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}
_QUANT_SCALARS = {torch.float16: "half", torch.bfloat16: "bfloat"}
_QUANT_NONFINITE_FLAG: ContextVar[torch.Tensor | None] = ContextVar(
    "omni_metal_quant_nonfinite_flag", default=None
)


def current_quantized_nonfinite_flag():
    return _QUANT_NONFINITE_FLAG.get()


@contextmanager
def step_quantized_finite_scope(device):
    """Share one 4-byte GPU non-finite flag across all AOT quantized layers in a step."""
    flag = torch.zeros(1, dtype=torch.int32, device=device)
    token = _QUANT_NONFINITE_FLAG.set(flag)
    try:
        yield flag
    finally:
        _QUANT_NONFINITE_FLAG.reset(token)
    if int(flag.item()) != 0:
        raise ValueError("activation and output must contain only finite values")


def _artifact_path(dtype):
    digest = hashlib.sha256(Path(__file__).read_bytes() + _SOURCE.read_bytes())
    digest.update(torch.__version__.encode())
    return (
        Path.home()
        / ".cache/vllm-omni-metal/aot/elementwise"
        / digest.hexdigest()
        / f"{_SCALARS[dtype]}.metallib"
    )


@cache
def _library(dtype):
    path = _artifact_path(dtype)
    if not path.exists() and not path.is_symlink():
        return None
    _check_artifact(path)
    return torch.mps.load_metallib(path)


def build_elementwise_kernels():
    """Offline, explicit Metal compiler invocation; no tool installation or dependency changes."""
    if (
        psutil.virtual_memory().available < 3 * 1024**3
        or shutil.disk_usage(Path.home()).free < 512 * 1024**2
    ):
        raise RuntimeError("elementwise build budget requires 3 GiB headroom and 512 MiB disk")
    if not shutil.which("xcrun"):
        raise RuntimeError("elementwise build requires an already installed Apple Metal compiler")
    found = subprocess.run(["xcrun", "--find", "metal"], capture_output=True, text=True, timeout=5)
    if found.returncode:
        raise RuntimeError("Apple Metal compiler unavailable; no tools are installed automatically")
    for dtype, scalar in _SCALARS.items():
        path = _artifact_path(dtype)
        for directory in (path.parent.parent.parent, path.parent.parent, path.parent):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            _check_private_directory(directory)
        with (path.parent / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists() or path.is_symlink():
                _check_artifact(path)
                continue
            with tempfile.TemporaryDirectory(prefix="build-", dir=path.parent) as temporary:
                source = Path(temporary) / "ops.metal"
                air = Path(temporary) / "ops.air"
                target = Path(temporary) / "ops.metallib"
                source.write_text(f"#define ELEMENTWISE_ELT {scalar}\n" + _SOURCE.read_text())
                subprocess.run(
                    [
                        "xcrun",
                        "metal",
                        "-std=metal3.1",
                        "-fno-fast-math",
                        "-c",
                        str(source),
                        "-o",
                        str(air),
                    ],
                    check=True,
                    timeout=60,
                )
                subprocess.run(
                    ["xcrun", "metallib", str(air), "-o", str(target)], check=True, timeout=60
                )
                os.replace(target, path)
    _library.cache_clear()
    return _artifact_path(torch.float16).parent


def supports_silu(x):
    return (
        x.device.type == "mps"
        and x.dtype in _SCALARS
        and not x.requires_grad
        and x.ndim in (1, 2, 3)
        and x.is_contiguous()
        and x.shape[-1] % 2 == 0
        and 0 < x.numel() < 2**31
        and _library(x.dtype) is not None
    )


def silu_and_mul(x):
    width = x.shape[-1] // 2
    result = torch.empty(x.shape[:-1] + (width,), dtype=x.dtype, device=x.device)
    _library(x.dtype).swiglu_rs_f16(
        x,
        x[..., width:],
        result,
        x.numel() // (2 * width),
        width,
        0,
        0,
        threads=result.numel(),
    )
    return result


def supports_add_rms_norm(x, residual, weight):
    """AOT add-before-norm domain; independent of the existing SwiGLU predicate."""
    return (
        x.device.type == "mps"
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.ndim > 0
        and 0 < x.numel() < 2**31
        and 0 < x.shape[-1] < 2**31
        and x.is_contiguous()
        and not x.requires_grad
        and residual.shape == x.shape
        and residual.dtype == x.dtype
        and residual.device == x.device
        and residual.is_contiguous()
        and not residual.requires_grad
        and weight is not None
        and weight.shape == (x.shape[-1],)
        and weight.dtype == x.dtype
        and weight.device == x.device
        and weight.is_contiguous()
        and not weight.requires_grad
        and _library(x.dtype) is not None
    )


def _supports_add_rms_norm_epsilon(epsilon):
    # Metal float constants cannot represent overflow or preserve subnormals.
    # Unsupported epsilon values must retain Torch's original semantics.
    return (
        isinstance(epsilon, (float, int))
        and 0 <= epsilon <= torch.finfo(torch.float32).max
        and math.isfinite(epsilon)
        and (epsilon == 0 or epsilon >= torch.finfo(torch.float32).tiny)
    )


def add_rms_norm(x, residual, weight, epsilon):
    """Return (cast-before-weight RMSNorm, cast residual sum), without mutation."""
    if not _supports_add_rms_norm_epsilon(epsilon):
        raise ValueError("AOT add_rms_norm requires zero or finite normal FP32 epsilon")
    if not supports_add_rms_norm(x, residual, weight):
        raise ValueError("unsupported AOT add_rms_norm inputs or missing artifact")
    result = torch.empty_like(x)
    summed = torch.empty_like(x)
    # Fixed 256-thread groups, not width threads: wide rows stride safely and
    # require only eight SIMD partials, with no width-sized threadgroup storage.
    _library(x.dtype).add_rms_norm_f16(
        x,
        residual,
        weight,
        result,
        summed,
        x.shape[-1],
        float(epsilon),
        threads=(256, x.numel() // x.shape[-1]),
        group_size=(256, 1),
    )
    return result, summed


def cached_neox_rope(x, cos, sin, rotary_dim):
    tokens, heads, dim = x.shape
    result = x.clone(memory_format=torch.contiguous_format)
    _library(x.dtype).rope_half_part_ftab_inplace_f16(
        result,
        cos.float().contiguous(),
        sin.float().contiguous(),
        heads,
        tokens,
        dim,
        rotary_dim,
        heads * dim,
        0,
        dim,
        threads=(dim, tokens, heads),
        group_size=(dim, 1, 1),
    )
    return result


def cached_neox_rope_qk(query, key, selected_cache, head_size):
    """Full-dimension NeoX Q/K; caller supplies validated contiguous cache rows."""
    tokens = selected_cache.shape[0]
    q_width, k_width = query.numel() // tokens, key.numel() // tokens
    out_q, out_k = torch.empty_like(query), torch.empty_like(key)
    _library(query.dtype).rope_qk_cached(
        query,
        key,
        selected_cache,
        out_q,
        out_k,
        (q_width, k_width, head_size),
        threads=((q_width + k_width) // 2, tokens),
        group_size=(256, 1),
    )
    return out_q, out_k


def supports_separate_silu(gate, up):
    """Existing AOT SwiGLU also supports independent, contiguous allocations."""
    return (
        gate.device.type == "mps"
        and gate.dtype in _SCALARS
        and up.device == gate.device
        and up.dtype == gate.dtype
        and up.shape == gate.shape
        and gate.is_contiguous()
        and up.is_contiguous()
        and not gate.is_neg()
        and not up.is_neg()
        and not gate.requires_grad
        and not up.requires_grad
        and 0 < gate.numel() < 2**31
        and _library(gate.dtype) is not None
    )


def separate_silu_mul(gate, up):
    """Launch separate-input SwiGLU without concatenating large projections."""
    if not supports_separate_silu(gate, up):
        raise ValueError("unsupported separate SiLU inputs or missing AOT artifact")
    result = torch.empty_like(gate)
    _library(gate.dtype).swiglu_f16(gate, up, result, gate.numel(), threads=gate.numel())
    return result


def _diffusion_source():
    return Path(__file__).parents[1] / "_native/diffusion_rotary.metal"


def _diffusion_artifact_path(dtype):
    digest = hashlib.sha256(Path(__file__).read_bytes() + _diffusion_source().read_bytes())
    digest.update(str(torch.__version__).encode())
    digest.update(str(Path(torch.__file__).resolve()).encode())
    return (
        Path.home()
        / ".cache/vllm-omni-metal/aot/diffusion"
        / digest.hexdigest()
        / f"{_SCALARS[dtype]}.metallib"
    )


@cache
def _diffusion_library(dtype):
    path = _diffusion_artifact_path(dtype)
    if not path.exists() and not path.is_symlink():
        return None
    _check_artifact(path)
    return torch.mps.load_metallib(path)


def build_diffusion_kernels():
    """Explicit offline preparation; requires the already installed Metal compiler.

    Ordinary installation packages shader source only. Workers only load matching
    artifacts and never call this builder or ``compile_shader``.
    """
    if (
        psutil.virtual_memory().available < 3 * 1024**3
        or shutil.disk_usage(Path.home()).free < 512 * 1024**2
    ):
        raise RuntimeError("diffusion build budget requires 3 GiB headroom and 512 MiB disk")
    if not shutil.which("xcrun"):
        raise RuntimeError("diffusion build requires an already installed Apple Metal compiler")
    found = subprocess.run(["xcrun", "--find", "metal"], capture_output=True, text=True, timeout=5)
    if found.returncode:
        raise RuntimeError("Apple Metal compiler unavailable; no tools are installed automatically")
    for dtype, scalar in _SCALARS.items():
        path = _diffusion_artifact_path(dtype)
        for directory in (path.parent.parent.parent, path.parent.parent, path.parent):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            _check_private_directory(directory)
        with (path.parent / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists() or path.is_symlink():
                _check_artifact(path)
                continue
            with tempfile.TemporaryDirectory(prefix="build-", dir=path.parent) as temporary:
                source = Path(temporary) / "ops.metal"
                air = Path(temporary) / "ops.air"
                target = Path(temporary) / "ops.metallib"
                source.write_text(
                    f"#define DIFFUSION_ELT {scalar}\n" + _diffusion_source().read_text()
                )
                subprocess.run(
                    [
                        "xcrun",
                        "metal",
                        "-std=metal3.1",
                        "-fno-fast-math",
                        "-c",
                        str(source),
                        "-o",
                        str(air),
                    ],
                    check=True,
                    timeout=60,
                )
                subprocess.run(
                    ["xcrun", "metallib", str(air), "-o", str(target)], check=True, timeout=60
                )
                os.replace(target, path)
    _diffusion_library.cache_clear()
    return _diffusion_artifact_path(torch.float16).parent


def supports_interleaved_rotary(x, freqs):
    return (
        x.device.type == "mps"
        and x.dtype in _SCALARS
        and x.ndim == 4
        and x.shape[-1] > 0
        and x.shape[-1] % 2 == 0
        and 0 < x.numel() < 2**31
        and x.is_contiguous()
        and not x.is_neg()
        and not x.requires_grad
        and freqs.device == x.device
        and freqs.dtype == torch.complex64
        and freqs.is_contiguous()
        and not freqs.is_conj()
        and not freqs.is_neg()
        and not freqs.requires_grad
        and (
            freqs.shape == (x.shape[1], x.shape[-1] // 2)
            or freqs.shape == (1, x.shape[1], x.shape[-1] // 2)
            or freqs.shape == (x.shape[0], x.shape[1], x.shape[-1] // 2)
        )
        and _diffusion_library(x.dtype) is not None
    )


def interleaved_rotary(x, freqs):
    """AOT FP32-complex multiply with adjacent pairs and a final dtype cast."""
    if not supports_interleaved_rotary(x, freqs):
        raise ValueError("unsupported interleaved rotary inputs or missing AOT artifact")
    result = torch.empty_like(x)
    _diffusion_library(x.dtype).interleaved_rotary(
        x,
        torch.view_as_real(freqs),
        result,
        (
            x.shape[1],
            x.shape[2],
            x.shape[3] // 2,
            x.numel() // 2,
            int(freqs.ndim == 3 and freqs.shape[0] != 1),
        ),
        threads=x.numel() // 2,
    )
    return result


def _diffusion_tensor_supported(x):
    return (
        x.device.type == "mps"
        and x.dtype in _SCALARS
        and x.is_contiguous()
        and not x.requires_grad
        and not x.is_neg()
        and not x.is_conj()
        and x.storage_offset() == 0
        and 0 < x.numel() < 2**31
    )


def _broadcast_matches(x, shape):
    try:
        return torch.broadcast_shapes(x.shape, shape) == shape
    except RuntimeError:
        return False


def supports_gated_residual_rms_adaln(residual, branch, gate, weight, shift, scale, eps):
    """Validated public inputs; conservative AOT domain, general broadcast strides."""
    return (
        0 < residual.ndim <= 8
        and 0 < residual.shape[-1] <= (7168 if residual.dtype == torch.float32 else 14336)
        and branch.shape == residual.shape
        and weight.shape == (residual.shape[-1],)
        and all(
            x.dtype == residual.dtype and x.device == residual.device
            for x in (branch, gate, weight, shift, scale)
        )
        and all(_broadcast_matches(x, residual.shape) for x in (gate, shift, scale))
        and all(
            _diffusion_tensor_supported(x) for x in (residual, branch, gate, weight, shift, scale)
        )
        and _supports_add_rms_norm_epsilon(eps)
        and _diffusion_library(residual.dtype) is not None
    )


def _broadcast_descriptor(x, shape):
    strides = (0,) * (len(shape) - x.ndim) + x.stride()
    sizes = (1,) * (len(shape) - x.ndim) + tuple(x.shape)
    return tuple(0 if size == 1 else stride for size, stride in zip(sizes, strides, strict=True))


def gated_residual_rms_adaln(residual, branch, gate, weight, shift, scale, eps):
    """Single dispatch, one group per row; no persistent/shared request scratch."""
    if not supports_gated_residual_rms_adaln(residual, branch, gate, weight, shift, scale, eps):
        raise ValueError("unsupported gated residual AdaLN inputs or missing AOT artifact")
    result, rounded = torch.empty_like(residual), torch.empty_like(residual)
    shape = tuple(residual.shape)
    descriptor = (len(shape),) + shape
    for x in (gate, shift, scale):
        descriptor += _broadcast_descriptor(x, shape)
    _diffusion_library(residual.dtype).gated_residual_rms_adaln(
        residual,
        branch,
        gate,
        weight,
        shift,
        scale,
        result,
        rounded,
        descriptor,
        float(eps),
        threads=(256, residual.numel() // shape[-1]),
        group_size=(256, 1),
    )
    return result, rounded


def supports_qk_norm_rotary(
    query, key, query_weight, key_weight, freqs, query_eps=1e-6, key_eps=1e-6
):
    return (
        query.ndim == 4
        and key.ndim == 4
        and query.shape[:2] == key.shape[:2]
        and query.shape[-1] == key.shape[-1]
        and query.dtype == key.dtype
        and query.device == key.device
        and query.shape[2] > 0
        and key.shape[2] > 0
        and 0 < query.shape[-1] <= 65536
        and query.shape[-1] % 2 == 0
        and _diffusion_tensor_supported(query)
        and _diffusion_tensor_supported(key)
        and all(
            weight is None
            or (
                weight.dtype == query.dtype
                and weight.device == query.device
                and weight.shape == (query.shape[-1],)
                and _diffusion_tensor_supported(weight)
            )
            for weight in (query_weight, key_weight)
        )
        and freqs.is_contiguous()
        and not freqs.is_conj()
        and not freqs.is_neg()
        and not freqs.requires_grad
        and freqs.storage_offset() == 0
        and freqs.dtype == torch.complex64
        and freqs.device == query.device
        and freqs.shape
        in (
            (query.shape[1], query.shape[-1] // 2),
            (1, query.shape[1], query.shape[-1] // 2),
            (query.shape[0], query.shape[1], query.shape[-1] // 2),
        )
        and _supports_add_rms_norm_epsilon(query_eps)
        and _supports_add_rms_norm_epsilon(key_eps)
        and _diffusion_library(query.dtype) is not None
    )


def qk_norm_rotary(query, key, query_weight, key_weight, freqs, query_eps=1e-6, key_eps=1e-6):
    """Single dispatch across both Q and K heads, no norm intermediate tensors."""
    if not supports_qk_norm_rotary(query, key, query_weight, key_weight, freqs, query_eps, key_eps):
        raise ValueError("unsupported QK norm rotary inputs or missing AOT artifact")
    q_out, k_out = torch.empty_like(query), torch.empty_like(key)
    b, s, qh, d = query.shape
    kh = key.shape[2]
    _diffusion_library(query.dtype).qk_norm_rotary(
        query,
        key,
        query if query_weight is None else query_weight,
        key if key_weight is None else key_weight,
        torch.view_as_real(freqs),
        q_out,
        k_out,
        (
            s,
            qh,
            kh,
            d,
            int(freqs.ndim == 3 and freqs.shape[0] != 1),
            int(query_weight is not None),
            int(key_weight is not None),
        ),
        float(query_eps),
        float(key_eps),
        threads=(256, b * s * (qh + kh)),
        group_size=(256, 1),
    )
    return q_out, k_out


def _quant_artifact_path(dtype):
    digest = hashlib.sha256(Path(__file__).read_bytes() + _QUANT_SOURCE.read_bytes())
    digest.update(torch.__version__.encode())
    return (
        Path.home()
        / ".cache/vllm-omni-metal/aot/quantized_matmul"
        / digest.hexdigest()
        / f"{_QUANT_SCALARS[dtype]}.metallib"
    )


@cache
def _quant_library(dtype):
    if dtype not in _QUANT_SCALARS:
        return None
    path = _quant_artifact_path(dtype)
    if not path.exists() and not path.is_symlink():
        return None
    _check_artifact(path)
    return torch.mps.load_metallib(path)


def has_quantized_matmul(dtype):
    return _quant_library(dtype) is not None


def build_quantized_matmul_kernels():
    """Offline, explicit Metal compiler invocation for affine group64 W4A16/W8A16."""
    if (
        psutil.virtual_memory().available < 3 * 1024**3
        or shutil.disk_usage(Path.home()).free < 512 * 1024**2
    ):
        raise RuntimeError("quantized_matmul build requires 3 GiB headroom and 512 MiB disk")
    if not shutil.which("xcrun"):
        raise RuntimeError("quantized_matmul build requires an installed Apple Metal compiler")
    found = subprocess.run(["xcrun", "--find", "metal"], capture_output=True, text=True, timeout=5)
    if found.returncode:
        raise RuntimeError("Apple Metal compiler unavailable; no tools are installed automatically")
    for dtype, scalar in _QUANT_SCALARS.items():
        path = _quant_artifact_path(dtype)
        for directory in (path.parent.parent.parent, path.parent.parent, path.parent):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            _check_private_directory(directory)
        with (path.parent / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists() or path.is_symlink():
                _check_artifact(path)
                continue
            with tempfile.TemporaryDirectory(prefix="build-", dir=path.parent) as temporary:
                source = Path(temporary) / "quantized_matmul.metal"
                air = Path(temporary) / "quantized_matmul.air"
                target = Path(temporary) / "quantized_matmul.metallib"
                source.write_text(f"#define QMV_ELT {scalar}\n" + _QUANT_SOURCE.read_text())
                subprocess.run(
                    [
                        "xcrun",
                        "metal",
                        "-std=metal3.1",
                        "-fno-fast-math",
                        "-c",
                        str(source),
                        "-o",
                        str(air),
                    ],
                    check=True,
                    timeout=60,
                )
                subprocess.run(
                    ["xcrun", "metallib", str(air), "-o", str(target)], check=True, timeout=60
                )
                os.replace(target, path)
    _quant_library.cache_clear()
    return _quant_artifact_path(torch.float16).parent


def supports_quantized_matmul(x, w_packed, scales, offsets, *, bits, bias=None):
    if bits not in (4, 8):
        return False
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "mps"
        or x.dtype not in _QUANT_SCALARS
        or x.ndim < 1
        or not x.is_contiguous()
        or x.requires_grad
    ):
        return False
    k = x.shape[-1]
    if k <= 0 or k % 64 != 0:
        return False
    rows = x.numel() // k
    if rows <= 0:
        return False
    packed_cols = k // (32 // bits)
    num_groups = k // 64
    if (
        not isinstance(w_packed, torch.Tensor)
        or w_packed.device != x.device
        or w_packed.dtype not in (torch.int32, torch.uint32)
        or w_packed.ndim != 2
        or w_packed.shape[1] != packed_cols
        or not w_packed.is_contiguous()
    ):
        return False
    n = w_packed.shape[0]
    if n <= 0:
        return False
    for tensor in (scales, offsets):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != x.device
            or tensor.dtype != x.dtype
            or tensor.shape != (n, num_groups)
            or not tensor.is_contiguous()
        ):
            return False
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.device != x.device
        or bias.dtype != x.dtype
        or bias.shape != (n,)
        or not bias.is_contiguous()
    ):
        return False
    return _quant_library(x.dtype) is not None


def quantized_matmul(x, w_packed, scales, offsets, *, bits, bias=None, nonfinite_flag=None):
    """Zero-bridge Torch-stream affine group64 W4A16/W8A16 linear projection."""
    if not supports_quantized_matmul(x, w_packed, scales, offsets, bits=bits, bias=bias):
        raise ValueError("unsupported quantized_matmul inputs or missing AOT artifact")
    k = x.shape[-1]
    rows = x.numel() // k
    n = w_packed.shape[0]
    result = torch.empty((*x.shape[:-1], n), dtype=x.dtype, device=x.device)
    flag = nonfinite_flag
    if flag is None:
        flag = _QUANT_NONFINITE_FLAG.get()
    if flag is None:
        flag = torch.zeros(1, dtype=torch.int32, device=x.device)
    lib = _quant_library(x.dtype)
    if rows == 1:
        kernel = lib.qmv_affine_w4_g64 if bits == 4 else lib.qmv_affine_w8_g64
        groups_x = (n + 7) // 8
        kernel(
            x,
            w_packed,
            scales,
            offsets,
            scales if bias is None else bias,
            result,
            flag,
            int(rows),
            int(n),
            int(k),
            int(bias is not None),
            threads=(groups_x * 64, 1),
            group_size=(64, 1),
        )
    elif rows < 24:
        kernel = lib.qmm_affine_w4_g64 if bits == 4 else lib.qmm_affine_w8_g64
        groups_x = (n + 31) // 32
        groups_y = (rows + 7) // 8
        kernel(
            x,
            w_packed,
            scales,
            offsets,
            scales if bias is None else bias,
            result,
            flag,
            int(rows),
            int(n),
            int(k),
            int(bias is not None),
            threads=(groups_x * 128, groups_y),
            group_size=(128, 1),
        )
    else:
        kernel = lib.qmm_large_affine_w4_g64 if bits == 4 else lib.qmm_large_affine_w8_g64
        groups_x = (n + 31) // 32
        groups_y = (rows + 31) // 32
        kernel(
            x,
            w_packed,
            scales,
            offsets,
            scales if bias is None else bias,
            result,
            flag,
            int(rows),
            int(n),
            int(k),
            int(bias is not None),
            threads=(groups_x * 128, groups_y),
            group_size=(128, 1),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diffusion", action="store_true", help="Also prepare diffusion rotary and norm fusions"
    )
    parser.add_argument(
        "--quantized",
        action="store_true",
        help="Also prepare Torch-stream affine group64 W4A16/W8A16 matmul kernels",
    )
    args = parser.parse_args()
    print(build_elementwise_kernels())
    if args.diffusion:
        print(build_diffusion_kernels())
    if args.quantized:
        print(build_quantized_matmul_kernels())
