# SPDX-License-Identifier: Apache-2.0
import uuid
from multiprocessing import shared_memory
from pathlib import Path

import pytest
import torch

from vllm_omni_metal.execution.shm_connector import MetalSharedMemoryConnector


@pytest.mark.parametrize("with_metadata", [False, True])
def test_long_logical_keys_roundtrip_and_cleanup(with_metadata):
    sender = MetalSharedMemoryConnector({})
    receiver = MetalSharedMemoryConnector({})
    key = "request-" + uuid.uuid4().hex + "_stage0_replica0_chunk0"
    value = {"codes": {"audio": torch.arange(16).reshape(2, 8)}, "finished": True}
    try:
        success, size, metadata = sender.put("0", "1", key, value)
        assert success and size > 0
        assert len(metadata["shm"]["name"].encode()) < 31
        result = receiver.get("0", "1", key, metadata if with_metadata else None)
        assert result is not None
        payload, _ = result
        assert payload["finished"] is True
        torch.testing.assert_close(payload["codes"]["audio"], value["codes"]["audio"])
        assert receiver.get("0", "1", key) is None
        sender.reap_consumed()
        assert not sender._pending_keys
        assert not Path(sender._lock_path(key)).exists()
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=metadata["shm"]["name"])
    finally:
        sender.cleanup(key)
        sender.close()
        receiver.close()


def test_cleanup_prefix_counts_unconsumed_segments_and_isolates_requests():
    sender = MetalSharedMemoryConnector({})
    prefix = f"request-{uuid.uuid4().hex}_0_"
    keys = [f"{prefix}0", f"{prefix}1", f"{prefix}other_0"]
    try:
        for key in keys:
            assert sender.put("0", "1", key, {"value": key})[0]
        assert sender.cleanup_prefix(prefix) == 2
        assert sender.cleanup_prefix(prefix) == 0
        assert sender.get("0", "1", keys[0]) is None
        assert sender.get("0", "1", keys[1]) is None
        assert sender.get("0", "1", keys[2])[0] == {"value": keys[2]}
    finally:
        for key in keys:
            sender.cleanup(key)
        sender.close()


def test_lock_paths_cannot_escape_private_directory():
    connector = MetalSharedMemoryConnector({})
    assert Path(connector._lock_path("../../outside")).parent == connector.lock_dir
    assert connector._physical_key("a") != connector._physical_key("b")
    with pytest.raises(ValueError):
        connector._lock_path("")


def test_get_by_key_handles_darwin_einval_during_shm_creation(monkeypatch):
    import errno

    connector = MetalSharedMemoryConnector({})
    key = f"request-{uuid.uuid4().hex}_0_0"
    lock_path = Path(connector._lock_path(key))
    lock_path.touch(mode=0o600)

    def raise_einval(*args, **kwargs):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(shared_memory, "SharedMemory", raise_einval)
    try:
        assert connector.get("0", "1", key) is None
    finally:
        lock_path.unlink(missing_ok=True)
        connector.close()
