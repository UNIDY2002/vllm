# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Failure handling for the HF3FS metadata-backed secondary tier."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from vllm.v1.kv_offload.tiering.hf3fs_metadata_paged import HF3FSMetadataPagedTier
from vllm.v1.kv_offload.tiering.hf3fs_paged import _UncertainStagedIO


@pytest.mark.parametrize(("world_size", "data_parallel_size"), [(2, 1), (1, 2)])
def test_metadata_tier_rejects_multi_worker_configuration(
    world_size, data_parallel_size
):
    parallel = SimpleNamespace(
        world_size=world_size, data_parallel_size=data_parallel_size
    )
    spec = SimpleNamespace(config=SimpleNamespace(parallel=parallel))
    with pytest.raises(ValueError, match="requires a single worker"):
        HF3FSMetadataPagedTier(spec, None, "hf3fs", "/unused")


@pytest.mark.parametrize(
    ("error", "expected_release"),
    [(OSError("write failed"), [0, 1]), (_UncertainStagedIO("unknown"), None)],
)
def test_store_releases_pages_only_when_io_is_known_complete(error, expected_release):
    client = Mock()
    client.batch_key_exists.return_value = [False, False]
    client.allocate_pages_for_keys.return_value = {"a": 0, "b": 1}
    manager = HF3FSMetadataPagedTier.__new__(HF3FSMetadataPagedTier)
    manager._job_records = {}
    manager._block_size = 8
    manager._writer_lock = threading.Lock()
    manager._rank = 0
    manager._fd = 1
    manager._mount = "/test"
    manager._primary_kv_view = memoryview(bytearray(16))
    manager._direct = None
    manager._thread_client = lambda: client
    manager._encode_key = lambda key: key
    manager._pool = SimpleNamespace(enqueue_store=lambda jid, count, tasks: tasks[0]())
    job = SimpleNamespace(job_id=1, keys=["a", "b"], chunk_ids=[0, 1])

    with (
        patch(
            "vllm.v1.kv_offload.tiering.hf3fs_metadata_paged._paged_transfer",
            side_effect=error,
        ),
        pytest.raises(type(error)),
    ):
        manager.submit_store(job)

    if expected_release is None:
        client.confirm_write_for_keys.assert_not_called()
    else:
        client.confirm_write_for_keys.assert_called_once_with(0, [], expected_release)


def test_store_reserves_one_page_for_duplicate_keys():
    client = Mock()
    client.batch_key_exists.return_value = [False, False, False]
    client.allocate_pages_for_keys.return_value = {"a": 4, "b": 5}
    manager = HF3FSMetadataPagedTier.__new__(HF3FSMetadataPagedTier)
    manager._job_records = {}
    manager._block_size = 8
    manager._writer_lock = threading.Lock()
    manager._rank = 0
    manager._fd = 1
    manager._mount = "/test"
    manager._primary_kv_view = memoryview(bytearray(24))
    manager._direct = None
    manager._thread_client = lambda: client
    manager._encode_key = lambda key: key
    manager._pool = SimpleNamespace(enqueue_store=lambda jid, count, tasks: tasks[0]())
    job = SimpleNamespace(job_id=1, keys=["a", "b", "a"], chunk_ids=[0, 1, 2])

    with patch(
        "vllm.v1.kv_offload.tiering.hf3fs_metadata_paged._paged_transfer"
    ) as transfer:
        manager.submit_store(job)

    client.allocate_pages_for_keys.assert_called_once_with(0, [("a", ""), ("b", "")])
    client.confirm_write_for_keys.assert_called_once_with(0, [("a", 4), ("b", 5)])
    assert transfer.call_args.args[3:5] == ([0, 8], [4, 5])


def test_capacity_failure_returns_partial_allocation_without_writing():
    client = Mock()
    client.batch_key_exists.return_value = [False, False]
    client.allocate_pages_for_keys.return_value = {"a": 4, "b": -1}
    manager = HF3FSMetadataPagedTier.__new__(HF3FSMetadataPagedTier)
    manager._job_records = {}
    manager._block_size = 8
    manager._writer_lock = threading.Lock()
    manager._rank = 0
    manager._fd = 1
    manager._mount = "/test"
    manager._primary_kv_view = memoryview(bytearray(16))
    manager._direct = None
    manager._thread_client = lambda: client
    manager._encode_key = lambda key: key
    manager._pool = SimpleNamespace(enqueue_store=lambda jid, count, tasks: tasks[0]())
    job = SimpleNamespace(job_id=1, keys=["a", "b"], chunk_ids=[0, 1])

    with (
        patch(
            "vllm.v1.kv_offload.tiering.hf3fs_metadata_paged._paged_transfer"
        ) as transfer,
        pytest.raises(OSError, match="capacity exhausted"),
    ):
        manager.submit_store(job)
    transfer.assert_not_called()
    client.confirm_write_for_keys.assert_called_once_with(0, [], [4])
