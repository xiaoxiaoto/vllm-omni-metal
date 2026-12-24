# SPDX-License-Identifier: Apache-2.0
require "uri"

class VllmOmniMetal < Formula
  desc "Native multi-stage vLLM-Omni inference on Apple Silicon"
  homepage "https://github.com/xiaoxiaoto/vllm-omni-metal"
  # Core wheels and the pinned Omni release use the 0.34.0 compatibility group.
  head "https://github.com/xiaoxiaoto/vllm-omni-metal.git", branch: "main"

  depends_on arch: :arm64
  depends_on macos: :sequoia
  depends_on "python@3.12"

  # Match vllm-metal: avoid expanding relative Mach-O library IDs.
  preserve_rpath

  resource "vllm" do
    url "https://github.com/vllm-project/vllm/releases/download/v0.34.0/vllm-0.34.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl",
        using: :nounzip
    sha256 "cd0abe2a9d698bc0bef36ac9aa38da34307c53572ddee60ca35faef280af99d2"
  end

  resource "vllm-metal" do
    url "https://github.com/vllm-project/vllm-metal/releases/download/v0.34.0/vllm_metal-0.34.0-cp312-cp312-macosx_15_0_arm64.whl",
        using: :nounzip
    sha256 "27141e0134e92358b494b3609df3a3f4be611852a9201b34ad7dbc0cbad8029f"
  end

  def install
    system "python3.12", "-m", "venv", libexec
    wheels = %w[vllm vllm-metal].map do |name|
      filename = URI::DEFAULT_PARSER.unescape(File.basename(URI.parse(resource(name).url).path))
      wheel = buildpath/filename
      cp resource(name).cached_download, wheel
      wheel
    end
    with_env(VLLM_OMNI_TARGET_DEVICE: "cpu", VLLM_OMNI_VERSION_OVERRIDE: "0.34.0+cpu") do
      system libexec/"bin/pip", "install", "--no-cache-dir", *wheels,
             "vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git@06a28821a7f72bdb436c3df656b10f67fded0846",
             buildpath
    end
    system libexec/"bin/pip", "check"

    # Homebrew removes RECORD files, but TVM-FFI uses these to find libraries.
    site_packages = libexec/"lib/python3.12/site-packages"
    %w[apache_tvm_ffi xgrammar].each do |package|
      record = site_packages.glob("#{package}-*.dist-info/RECORD").fetch(0)
      (pkgshare/"#{package}.record").write record.read
    end
    # Do not take over the vllm executable owned by vllm-metal.
    bin.install_symlink libexec/"bin/vllm-omni"
  end

  def post_install
    site_packages = libexec/"lib/python3.12/site-packages"
    %w[apache_tvm_ffi xgrammar].each do |package|
      metadata = site_packages.glob("#{package}-*.dist-info").fetch(0)
      cp pkgshare/"#{package}.record", metadata/"RECORD"
    end
  end

  def caveats
    <<~EOS
      Start an Omni server with a Metal-compatible deploy profile:
        vllm-omni serve /path/to/model --omni --deploy-config /path/to/metal-profile.yaml

      Python and all backends are installed in a private libexec environment.
      No environment activation is needed. The existing vllm command is unchanged.

      Optional tools are not built by installation, imports, or --help.
      Prepare them explicitly with this libexec Python after installation:
        #{libexec}/bin/python -I -m vllm_omni_metal.ops.mps_attention
        #{libexec}/bin/python -I -c 'from vllm_omni_metal.ops.mps_attention import get_mps_ops; assert get_mps_ops() is not None'
        #{libexec}/bin/python -I -m vllm_omni_metal.ops.aot_kernels --diffusion
        #{libexec}/bin/python -I -m vllm_omni_metal.ane.build --bridge
      Attention and ANE host tools require existing Apple Command Line Tools.
      AOT kernels additionally require an installed Apple Metal compiler; no tools
      are downloaded automatically. A missing Metal compiler is not an install failure.
      No startup/request compilation, model downloads, conversion, or calibration.

      ANE auto keeps GPU without approved weights and a whole-pipeline profile.
      Host tools do not establish ANE availability: the real YuE2 graph was
      rejected (relative L2 5.499% exceeds 1%); no ANE profile was approved.
      YuE2 generation evidence uses a separate model overlay, not stock Omni.
      This generic package bundles no model patches, registry, or media.
      Existing environments and running services are not migrated or restarted;
      stop services using this libexec before upgrading or preparing its tools.
    EOS
  end

  test do
    system libexec/"bin/python", "-I", "-c", <<~PYTHON
      from importlib import import_module
      from importlib.metadata import entry_points, version
      import torch
      from vllm_omni_metal import is_available
      from vllm_omni_metal.ane.runtime import DenseSwiGLU, TiledDenseSwiGLU, execution_scope
      from vllm_omni_metal.quantization.capture import CaptureSession, DiskCaptures
      from importlib.resources import files
      import sys
      from pathlib import Path
      import vllm_omni_metal
      assert Path(vllm_omni_metal.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
      for module in ('execution.autorelease', 'execution.compat', 'execution.runtime',
                     'execution.shm_connector', 'execution.streaming',
                     'native.attention', 'native.compat', 'native.runner', 'native.worker',
                     'diffusion.attention', 'diffusion.config', 'diffusion.ops', 'diffusion.worker',
                     'ops.mps_attention', 'ops.metal_attention', 'ops.aot_kernels',
                     'ops.normalization', 'ops.activation', 'ops.rotary',
                     'quantization.linear', 'quantization.engine',
                     'quantization.capture', 'quantization.adapter', 'quantization.runtime', 'quantization.mlx',
                     'ane.cache', 'ane.runtime', 'ane.build', 'ane.projection', 'ane.allocation'):
          import_module(f'vllm_omni_metal.{module}')
      # CPU-only mixed-precision profile contract (no packing or model execution).
      from vllm_omni_metal.quantization.linear import build_profile, validate_profile
      quantization_modules = {
          'w4': torch.nn.Linear(64, 8, dtype=torch.bfloat16).requires_grad_(False),
          'w8': torch.nn.Linear(64, 8, dtype=torch.bfloat16).requires_grad_(False),
          'bf16': torch.nn.Linear(7, 3, dtype=torch.bfloat16).requires_grad_(False),
      }
      quantization_profile = build_profile(
          quantization_modules, list(quantization_modules), scope='installation-contract-v2',
          calibration={'purpose': 'installation-contract-only'},
          precisions={'w4': 'w4a16', 'w8': 'w8a16', 'bf16': 'bf16'},
      )
      assert quantization_profile['schema'] == 2
      assert [
          (item['bits'], item['mode'], item['group_size'])
          for item in quantization_profile['modules'].values()
      ] == [(4, 'affine', 64), (8, 'affine', 64), (16, 'identity', None)]
      assert validate_profile(
          quantization_profile, quantization_modules, scope='installation-contract-v2',
      ) == list(quantization_modules)
      # End CPU-only profile contract.
      # CPU-only fused diffusion contract; no Metal build or model execution.
      from vllm_omni_metal.diffusion.ops import gated_residual_rms_adaln, qk_norm_rotary
      activation = torch.ones(1, 2, 4)
      normalized, residual = gated_residual_rms_adaln(
          activation, activation, torch.ones(4), torch.ones(4),
          torch.zeros(4), torch.zeros(4), 0.0,
      )
      torch.testing.assert_close(normalized, activation, atol=0, rtol=0)
      torch.testing.assert_close(residual, 2 * activation, atol=0, rtol=0)
      query = torch.ones(1, 1, 2, 4)
      key = -torch.ones(1, 1, 1, 4)
      rotated_q, rotated_k = qk_norm_rotary(
          query, key, None, None, torch.full((1, 2), 1j, dtype=torch.complex64), 0.0, 0.0,
      )
      torch.testing.assert_close(
          rotated_q, torch.tensor([-1., 1., -1., 1.]).expand_as(query), atol=0, rtol=0,
      )
      torch.testing.assert_close(
          rotated_k, torch.tensor([1., -1., 1., -1.]).expand_as(key), atol=0, rtol=0,
      )
      # End CPU-only fused diffusion contract.
      from vllm_omni_metal.platform import MetalOmniPlatform
      for path in (
          MetalOmniPlatform.get_omni_ar_worker_cls(),
          MetalOmniPlatform.get_omni_generation_worker_cls(),
          MetalOmniPlatform.get_diffusion_worker_cls(),
          MetalOmniPlatform.get_diffusion_model_runner_cls(),
          MetalOmniPlatform.get_diffusion_attn_backend_cls(None, 64),
      ):
          module, _, symbol = path.rpartition('.')
          assert isinstance(getattr(import_module(module), symbol), type), path
      for resource in (
          '_native/pytorch_backend/mps_ops.mm',
          '_native/metal/metal_device.h',
          '_native/metal/paged_attention_kernels.h',
          '_native/elementwise.metal',
          '_native/diffusion_rotary.metal',
          '_native/THIRD_PARTY_NOTICES.md',
          '_native/ane/ane-emitter.cc',
          '_native/ane/ane-emitter.h',
          '_native/ane/emit.cc',
          '_native/ane/bridge.swift',
          '_native/ane/LICENSE',
      ):
          assert files('vllm_omni_metal').joinpath(resource).is_file(), resource
      assert version('vllm') == '0.34.0+cpu'
      assert version('vllm-metal') == '0.34.0'
      assert version('vllm-omni') == '0.34.0+cpu'
      assert version('vllm-omni-metal') == version('vllm-omni').split('+', 1)[0]
      assert is_available()
      assert torch.Generator(device='mps') is not None
      assert any(e.name == 'omni_metal' and e.value == 'vllm_omni_metal:register_platform'
                 for e in entry_points(group='vllm_omni.platform_plugins'))
    PYTHON
    system libexec/"bin/python", "-I", "-m", "vllm_omni_metal.ops.mps_attention", "--help"
    system libexec/"bin/python", "-I", "-m", "vllm_omni_metal.ops.aot_kernels", "--help"
    system libexec/"bin/python", "-I", "-m", "vllm_omni_metal.ane.build", "--help"
    system libexec/"bin/python", "-I", "-m", "vllm_omni_metal.ane.projection", "--help"
    system libexec/"bin/python", "-I", bin/"vllm-omni", "--help"
  end
end
