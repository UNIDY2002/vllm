# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fault handling for direct secondary-tier reads into CPU primary memory."""

import sys
import threading
import types
from unittest import mock

import vllm.v1.kv_offload.tiering.hf3fs_paged as paged
from vllm.v1.kv_offload.tiering.base import JobResult
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.hf3fs_paged import (
    HF3FSPagedExperimentalTier,
    _direct_paged_transfer,
    _UncertainDirectIO,
    _undrained,
)


def test_partial_submission_defers_primary_chunk_release():
    class Ring:
        def __init__(self):
            self.count = 0

        def prepare(self, *args):
            if self.count:
                raise OSError("injected failure after first I/O")
            self.count += 1

    class Direct:
        def iov_for(self, offset, size):
            return offset, size

    io = types.ModuleType("hf3fs_fuse.io")
    io.__dict__["make_ioring"] = lambda *args, **kwargs: Ring()
    package = types.ModuleType("hf3fs_fuse")
    package.__dict__["io"] = io
    direct = Direct()

    def retain(ring, direct, count, event):
        _undrained.append((ring, direct, event))

    with (
        mock.patch.dict(sys.modules, {"hf3fs_fuse": package, "hf3fs_fuse.io": io}),
        mock.patch.object(paged, "_drain_direct_io", retain),
    ):
        try:
            _direct_paged_transfer(1, "/test", direct, [0, 16], [0, 1], 16, True, 2)
        except _UncertainDirectIO as exc:
            event = exc.release_event
            assert exc.num_succeeded == 0
        else:
            raise AssertionError("uncertain direct I/O was not reported")
    assert isinstance(event, threading.Event) and not event.is_set()
    assert _undrained[-1][1] is direct

    manager = HF3FSPagedExperimentalTier.__new__(HF3FSPagedExperimentalTier)
    manager._pending_release = {42: event}
    with mock.patch.object(
        FileSystemTierManager,
        "get_finished_jobs",
        lambda self: [JobResult(job_id=42, success=False)],
    ):
        result = manager.get_finished_jobs()[0]
    assert result.deferred_release is event and not event.is_set()
    assert manager._pending_release == {}
    _undrained.pop()


def test_observed_completions_release_quarantined_chunks():
    class Ring:
        def submit(self):
            return self

        def wait(self, **kwargs):
            return [
                types.SimpleNamespace(userdata=1),
                types.SimpleNamespace(userdata=0),
            ]

    event = threading.Event()
    paged._drain_direct_io(Ring(), object(), 2, event)
    assert event.wait(2), "all completions should allow deferred release"


def test_unrecoverable_drain_keeps_chunks_quarantined():
    attempts_done = threading.Event()

    class Ring:
        def __init__(self):
            self.attempts = 0

        def submit(self):
            self.attempts += 1
            if self.attempts == 3:
                attempts_done.set()
            raise OSError("persistent I/O failure")

    event, ring, direct = threading.Event(), Ring(), object()
    paged._drain_direct_io(ring, direct, 1, event)
    assert attempts_done.wait(2)
    assert not event.is_set()
    assert any(entry[0] is ring for entry in _undrained)


if __name__ == "__main__":
    test_partial_submission_defers_primary_chunk_release()
    test_observed_completions_release_quarantined_chunks()
    test_unrecoverable_drain_keeps_chunks_quarantined()
    print("DIRECT_IO_DEFERRED_RELEASE_PASS")
