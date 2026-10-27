# SPDX-License-Identifier: Apache-2.0
"""Native MLX execution; tiny fixtures do not approve deployment models."""

import copy
import gc
import json
import weakref
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vllm_omni_metal.quantization import mlx as quant


class Network(nn.Module):
    def __init__(self, dtype=mx.float16):
        super().__init__()
        self.layers = [nn.Linear(128, 64), nn.Linear(64, 32)]
        self.set_dtype(dtype)
        self.eval()

    def __call__(self, x):
        return self.layers[1](mx.tanh(self.layers[0](x)))


class FailingDict(dict):
    def __setitem__(self, key, value):
        raise RuntimeError("custom setter failure")


def captures(root):
    return {
        "layers.0": [
            (i, mx.random.normal((3, 128)).astype(root.layers[0].weight.dtype)) for i in range(4)
        ]
    }


def approve_for_fixture(profile):
    result = copy.deepcopy(profile)
    result["calibration"]["approved"] = True
    return quant.seal_profile(result)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_native_search_preserves_source_and_applies_selected_dtype(dtype):
    root = Network(dtype)
    source = root.layers[0]
    adapter = quant.MLXDenseAdapter(root)
    scope = adapter.scope({"seed": 42})
    samples = captures(root)
    state = [mx.array(x) for x in mx.random.state]
    result = quant.MLXDynamicEngine.search(adapter, samples, scope=scope)
    assert root.layers[0] is source
    assert all(bool(mx.array_equal(a, b)) for a, b in zip(state, mx.random.state, strict=True))
    with pytest.raises(ValueError, match="approved"):
        adapter.apply(result["profile"], scope=scope)
    applied = adapter.apply(approve_for_fixture(result["profile"]), scope=scope)
    assert list(applied) == ["layers.0"]
    assert all(bool(mx.array_equal(a, b)) for a, b in zip(state, mx.random.state, strict=True))
    x = mx.ones((2, 128), dtype=dtype)
    output = root(x)
    mx.eval(output)
    assert output.dtype == dtype and output.shape == (2, 32)
    assert bool(mx.all(mx.isfinite(output)))
    if dtype == mx.float32:
        assert result["precisions"] == {"layers.0": "fp32"}
        assert root.layers[0] is source


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_native_packed_execution_and_source_release(bits, dtype):
    root = Network(dtype)
    source = root.layers[0]
    reference = nn.QuantizedLinear.from_linear(source, group_size=64, bits=bits)
    packed = quant.NativeQuantizedLinear(source, bits=bits)
    assert packed.training == source.training
    x = mx.random.normal((2, 3, 128)).astype(dtype)
    expected, actual = reference(x), packed(x)
    mx.eval(expected, actual)
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )
    with pytest.raises(ValueError, match="dtype|width"):
        packed(x.astype(mx.float32))
    ref = weakref.ref(source)
    root.layers[0] = packed
    del source, reference
    gc.collect()
    assert ref() is None
    assert packed.storage_bytes < 64 * 128 * 2 + 64 * 2


def test_scope_binds_unselected_state_config_code_and_training():
    root = Network()
    adapter = quant.MLXDenseAdapter(root)
    original = adapter.scope({"seed": 42})
    assert original == quant.MLXDenseAdapter(copy.deepcopy(root)).scope({"seed": 42})
    assert original != adapter.scope({"seed": 43})
    root.layers[1].weight = root.layers[1].weight + mx.array(1, dtype=mx.float16)
    assert original != adapter.scope({"seed": 42})
    original = adapter.scope(None)
    root.scale = 2.0
    assert original != adapter.scope(None)
    original = adapter.scope(None)
    root.train()
    assert original != adapter.scope(None)


@pytest.mark.parametrize("kind", ["module", "tensor", "view"])
def test_aliases_are_rejected_before_replacement(kind):
    root = Network()
    if kind == "module":
        root.alias = root.layers[0]
    elif kind == "tensor":
        root.alias = root.layers[0].weight
    else:
        root.alias = root.layers[0].weight[:, :64]
    with pytest.raises(ValueError, match="shared|alias"):
        quant.MLXDynamicEngine.search(quant.MLXDenseAdapter(root), captures(root), scope="test")


def test_stale_or_invalid_profile_is_transactional():
    root = Network()
    adapter = quant.MLXDenseAdapter(root)
    result = quant.MLXDynamicEngine.search(adapter, captures(root), scope="test")
    profile = approve_for_fixture(result["profile"])
    source = root.layers[0]
    root.layers[0].weight = root.layers[0].weight + mx.array(1, dtype=mx.float16)
    with pytest.raises(ValueError, match="source|descriptor"):
        adapter.apply(profile, scope="test")
    assert root.layers[0] is source


def test_provider_default_off_and_explicit_admission(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_METAL_QUANTIZATION", raising=False)
    monkeypatch.setenv("VLLM_OMNI_METAL_QUANTIZATION", "dynamic")
    root = Network()
    assert quant.configure_vllm_model(root, None, runtime="mlx")["mode"] == "off"
    monkeypatch.setenv("VLLM_METAL_QUANTIZATION", "dynamic")
    with pytest.raises(ValueError, match="PROFILE"):
        quant.configure_vllm_model(root, None, runtime="mlx")
    adapter = quant.MLXDenseAdapter(root)
    scope = adapter.scope(None)
    profile = quant.MLXDynamicEngine.search(adapter, captures(root), scope=scope)["profile"]
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    path.chmod(0o600)
    monkeypatch.setenv("VLLM_METAL_QUANTIZATION_PROFILE", str(path))
    with pytest.raises(ValueError, match="approved"):
        quant.configure_vllm_model(root, None, runtime="mlx")
    path.write_text(json.dumps(approve_for_fixture(profile)))
    metadata = quant.configure_vllm_model(root, None, runtime="mlx")
    assert metadata["approved"] and metadata["runtime"] == "mlx"
    assert metadata == quant.configure_vllm_model(root, None, runtime="mlx")
    monkeypatch.setenv("VLLM_METAL_QUANTIZATION", "off")
    with pytest.raises(ValueError, match="disabled in place"):
        quant.configure_vllm_model(root, None, runtime="mlx")


def test_provider_rejects_execution_combinations_before_reading_profile(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_QUANTIZATION", "dynamic")
    monkeypatch.setenv("VLLM_METAL_QUANTIZATION_PROFILE", "/not/read.json")
    config = SimpleNamespace(lora_config=object())
    with pytest.raises(NotImplementedError, match="LoRA"):
        quant.configure_vllm_model(Network(), config, runtime="mlx")


def test_omni_and_base_share_the_same_native_profile(monkeypatch, tmp_path):
    from vllm_omni_metal.quantization import runtime

    root = Network()
    adapter = quant.MLXDenseAdapter(root)
    scope = runtime.model_scope(root, {"seed": 1}, runtime="mlx")
    assert scope == adapter.scope({"seed": 1})
    result = quant.MLXDynamicEngine.search(adapter, captures(root), scope=scope)
    path = tmp_path / "approved.json"
    path.write_text(json.dumps(approve_for_fixture(result["profile"])))
    path.chmod(0o600)
    monkeypatch.setenv(runtime.MODE_ENV, "dynamic")
    monkeypatch.setenv(runtime.PROFILE_ENV, str(path))
    metadata = runtime.configure_model_quantization(root, {"seed": 1}, runtime="mlx")
    assert metadata["approved"] and metadata["selected"] == ["layers.0"]
    output = root(mx.ones((1, 128), dtype=mx.float16))
    mx.eval(output)
    assert bool(mx.all(mx.isfinite(output)))


@pytest.mark.parametrize("mutation", ["few", "duplicate", "nonfinite", "dtype", "unknown"])
def test_invalid_capture_never_mutates_model(mutation):
    root = Network()
    original = root.layers[0]
    samples = captures(root)
    if mutation == "few":
        samples["layers.0"].pop()
    elif mutation == "duplicate":
        samples["layers.0"][1] = samples["layers.0"][0]
    elif mutation == "nonfinite":
        samples["layers.0"][0] = (0, mx.full((3, 128), float("nan"), dtype=mx.float16))
    elif mutation == "dtype":
        samples["layers.0"][0] = (0, mx.ones((3, 128), dtype=mx.float32))
    else:
        samples["missing"] = samples.pop("layers.0")
    with pytest.raises((ValueError, KeyError)):
        quant.MLXDynamicEngine.search(quant.MLXDenseAdapter(root), samples, scope="test")
    assert root.layers[0] is original


def test_capture_budget_and_malformed_samples_are_rejected():
    root = Network()
    adapter = quant.MLXDenseAdapter(root)
    with pytest.raises(ValueError, match="budget"):
        quant.MLXDynamicEngine.search(adapter, captures(root), scope="test", max_capture_bytes=1)
    with pytest.raises(ValueError, match="pairs"):
        quant.MLXDynamicEngine.search(adapter, {"layers.0": [1]}, scope="test")


def test_nonfinite_execution_and_dtype_mutation_are_rejected():
    source = nn.Linear(128, 64)
    source.set_dtype(mx.float16)
    packed = quant.NativeQuantizedLinear(source, bits=8)
    assert packed.metal_requires_eager
    with pytest.raises(ValueError, match="finite"):
        packed(mx.full((1, 128), float("inf"), dtype=mx.float16))
    packed.scales = packed.scales.astype(mx.float32)
    with pytest.raises(ValueError, match="storage dtype"):
        packed(mx.ones((1, 128), dtype=mx.float16))


def test_scope_binds_public_container_execution_state():
    root = Network()
    root.options = {"scale": 1.0, "steps": [1, 2], "empty": []}
    adapter = quant.MLXDenseAdapter(root)
    initial = adapter.scope(None)
    root.options["scale"] = 2.0
    assert adapter.scope(None) != initial
    initial = adapter.scope(None)
    root.options["steps"].append(3)
    assert adapter.scope(None) != initial
    initial = adapter.scope(None)
    root.options["empty"] = ()
    assert adapter.scope(None) != initial


def test_custom_setter_is_rejected_before_any_mutation():
    root = Network()
    root.custom = FailingDict(projection=nn.Linear(128, 64))
    root.custom["projection"].set_dtype(mx.float16)
    source = root.layers[0]
    samples = captures(root)
    samples["custom.projection"] = samples["layers.0"]
    with pytest.raises(ValueError, match="writable|setter"):
        quant.MLXDynamicEngine.search(quant.MLXDenseAdapter(root), samples, scope="test")
    assert root.layers[0] is source
