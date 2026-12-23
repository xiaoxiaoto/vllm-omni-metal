# SPDX-License-Identifier: Apache-2.0
"""Inline diffusion workers must release pipeline-owned operator threads."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from vllm_omni_metal.diffusion.worker import MetalDiffusionWorker


@pytest.mark.parametrize("fail_after_close", [False, True])
def test_shutdown_joins_operator_threads_and_releases_runner(fail_after_close):
    class Pipeline:
        def __init__(self):
            self.pool = ThreadPoolExecutor(max_workers=1)
            self.result = self.pool.submit(lambda: 42)
            self.closes = 0

        def close_metal_operators(self):
            self.closes += 1
            self.pool.shutdown(wait=True)
            if fail_after_close:
                raise RuntimeError("operator release failed")

    pipeline = Pipeline()
    worker = object.__new__(MetalDiffusionWorker)
    worker.model_runner = SimpleNamespace(pipeline=pipeline)
    assert not getattr(worker, "_shutdown_complete", False)
    if fail_after_close:
        with pytest.raises(RuntimeError, match="operator release failed"):
            worker.shutdown()
    else:
        worker.shutdown()
    assert pipeline.result.done()
    assert worker.model_runner is None
    assert worker._shutdown_complete
    assert not any(thread.is_alive() for thread in pipeline.pool._threads)
    worker.shutdown()
    assert pipeline.closes == 1


def test_diffusion_output_wait_device_ready_skips_mps_record_stream(monkeypatch):
    import torch
    from vllm_omni.diffusion.data import DiffusionOutput

    if not torch.backends.mps.is_available():
        pytest.skip("MPS is required for real DiffusionOutput sync verification")

    from vllm_omni_metal.execution.compat import patch_diffusion_output_sync
    from vllm_omni_metal.platform import MetalOmniPlatform

    patch_diffusion_output_sync()
    patch_diffusion_output_sync()  # idempotent
    assert getattr(DiffusionOutput._wait_device_ready, "_omni_metal_patch", False)

    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="mps", dtype=torch.float16)
    output = DiffusionOutput(output={"payload": {"video": tensor}})
    output._record_device_ready()
    assert output._ready_event is None
    assert len(output._ready_tensors) == 1

    output._wait_device_ready()
    assert output._ready_tensors == ()
    assert output._ready_event is None
    assert torch.equal(output.output["payload"]["video"].cpu(), tensor.cpu())

    # Non-MPS tensors preserve upstream record_stream delegation.
    recorded = []

    class FakeTensor:
        device = torch.device("cpu")

        def record_stream(self, stream):
            recorded.append(stream)

    class FakeEvent:
        def __init__(self):
            self.waited = False

        def wait(self):
            self.waited = True

    monkeypatch.setattr(torch.accelerator, "current_stream", lambda dev: ("stream", dev))
    fake = DiffusionOutput(output=None)
    event = FakeEvent()
    fake._ready_event = event
    fake._ready_tensors = (FakeTensor(),)
    fake._wait_device_ready()
    assert event.waited is True
    assert recorded == [("stream", torch.device("cpu"))]
    assert fake._ready_tensors == ()
    assert fake._ready_event is None

    # get_diffusion_worker_cls ensures the bridge is armed before DiffusionEngine runs.
    assert MetalOmniPlatform.get_diffusion_worker_cls().endswith("MetalDiffusionWorker")
