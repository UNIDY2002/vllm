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


def test_incomplete_completion_quarantines_primary_until_remainder_arrives():
    class Ring:
        def __init__(self):
            self.calls = 0
            self.allow_completion = threading.Event()

        def prepare(self, *args):
            pass

        def submit(self):
            return self

        def wait(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return [types.SimpleNamespace(userdata=0, result=16)]
            assert self.allow_completion.wait(2)
            return [types.SimpleNamespace(userdata=1, result=16)]

    class Direct:
        def iov_for(self, offset, size):
            return offset, size

    ring = Ring()
    io = types.ModuleType("hf3fs_fuse.io")
    io.__dict__["make_ioring"] = lambda *args, **kwargs: ring
    package = types.ModuleType("hf3fs_fuse")
    package.__dict__["io"] = io
    with mock.patch.dict(sys.modules, {"hf3fs_fuse": package, "hf3fs_fuse.io": io}):
        try:
            _direct_paged_transfer(1, "/test", Direct(), [0, 16], [0, 1], 16, True, 2)
        except _UncertainDirectIO as exc:
            event = exc.release_event
            assert exc.num_succeeded == 0
        else:
            raise AssertionError("incomplete completion was not quarantined")
        assert not event.is_set()
        ring.allow_completion.set()
        assert event.wait(2)


def test_write_stages_data_even_when_direct_primary_is_available():
    class Iovec:
        def __init__(self, shm):
            self.shm = shm

        def __getitem__(self, key):
            return bytes(self.shm.buf[key])

    class Ring:
        def __init__(self):
            self.payloads = []

        def prepare(self, data, read, fd, offset, userdata):
            self.payloads.append(data)

        def submit(self):
            return self

        def wait(self, **kwargs):
            return [
                types.SimpleNamespace(userdata=i, result=len(data))
                for i, data in enumerate(self.payloads)
            ]

    ring = Ring()
    io = types.ModuleType("hf3fs_fuse.io")
    io.__dict__["make_ioring"] = lambda *args, **kwargs: ring
    io.__dict__["make_iovec"] = lambda shm, mount: Iovec(shm)
    package = types.ModuleType("hf3fs_fuse")
    package.__dict__["io"] = io
    with (
        mock.patch.dict(sys.modules, {"hf3fs_fuse": package, "hf3fs_fuse.io": io}),
        mock.patch.object(paged, "_direct_paged_transfer", side_effect=AssertionError),
        mock.patch.dict("os.environ", {"VLLM_HF3FS_PAGE_BATCH": "2"}),
    ):
        written = paged._paged_transfer(
            1,
            "/test",
            memoryview(bytearray(b"abcdefghijklmnop")),
            [0, 8],
            [0, 1],
            8,
            False,
            direct=object(),
        )
    assert written == 2
    assert ring.payloads == [b"abcdefgh", b"ijklmnop"]


def test_local_index_stores_duplicate_keys_once():
    manager = HF3FSPagedExperimentalTier.__new__(HF3FSPagedExperimentalTier)
    manager._job_records = {}
    manager._block_size = 8
    manager._index_lock = threading.Lock()
    manager._index = {}
    manager._reserved = set()
    manager._next_page = 0
    manager._max_pages = 2
    manager._fd = 1
    manager._mount = "/test"
    manager._primary_kv_view = memoryview(bytearray(24))
    manager._direct = None
    manager._pool = types.SimpleNamespace(
        enqueue_store=lambda jid, count, tasks: tasks[0]()
    )
    job = types.SimpleNamespace(job_id=1, keys=["a", "b", "a"], chunk_ids=[0, 1, 2])
    with mock.patch.object(paged, "_paged_transfer") as transfer:
        manager.submit_store(job)
    assert manager._index == {"a": 0, "b": 1}
    assert transfer.call_args.args[3:5] == ([0, 8], [0, 1])


def test_transfer_rejects_mismatched_page_and_offset_counts():
    io = types.ModuleType("hf3fs_fuse.io")
    io.__dict__["make_ioring"] = mock.Mock()
    io.__dict__["make_iovec"] = mock.Mock()
    package = types.ModuleType("hf3fs_fuse")
    package.__dict__["io"] = io
    with mock.patch.dict(sys.modules, {"hf3fs_fuse": package, "hf3fs_fuse.io": io}):
        try:
            paged._paged_transfer(
                1, "/test", memoryview(bytearray(16)), [0], [0, 1], 8, True
            )
        except ValueError as exc:
            assert "same length" in str(exc)
        else:
            raise AssertionError("mismatched transfer was not rejected")
    io.make_ioring.assert_not_called()


def test_malformed_direct_completion_defers_release():
    class Ring:
        def prepare(self, *args):
            pass

        def submit(self):
            return self

        def wait(self, **kwargs):
            return [types.SimpleNamespace(userdata=None, result=8)]

    class Direct:
        def iov_for(self, offset, size):
            return offset

    io = types.ModuleType("hf3fs_fuse.io")
    io.__dict__["make_ioring"] = lambda *args, **kwargs: Ring()
    package = types.ModuleType("hf3fs_fuse")
    package.__dict__["io"] = io
    with (
        mock.patch.dict(sys.modules, {"hf3fs_fuse": package, "hf3fs_fuse.io": io}),
        mock.patch.object(paged, "_drain_direct_io") as drain,
    ):
        try:
            _direct_paged_transfer(1, "/test", Direct(), [0], [0], 8, True, 1)
        except _UncertainDirectIO as exc:
            assert not exc.release_event.is_set()
        else:
            raise AssertionError("malformed completion was not quarantined")
    drain.assert_called_once()


def test_unrecoverable_drain_keeps_chunks_quarantined():
    attempts_done = threading.Event()
    can_complete = threading.Event()

    class Ring:
        def __init__(self):
            self.attempts = 0

        def submit(self):
            self.attempts += 1
            if can_complete.is_set():
                return self
            if self.attempts == 3:
                attempts_done.set()
            raise OSError("persistent I/O failure")

        def wait(self, **kwargs):
            return [types.SimpleNamespace(userdata=0)]

    event, ring, direct = threading.Event(), Ring(), object()
    paged._drain_direct_io(ring, direct, 1, event)
    assert attempts_done.wait(2)
    assert not event.is_set()
    assert any(entry[0] is ring for entry in _undrained)
    can_complete.set()
    assert event.wait(2)


def test_drain_rejects_reset_until_direct_io_is_quiescent():
    event, direct = threading.Event(), object()
    entry = (object(), direct, event)
    manager = HF3FSPagedExperimentalTier.__new__(HF3FSPagedExperimentalTier)
    manager._direct = direct
    _undrained.append(entry)
    try:
        with (
            mock.patch.object(FileSystemTierManager, "drain_jobs"),
            mock.patch.object(paged, "_DIRECT_DRAIN_TIMEOUT_SECONDS", 0),
        ):
            try:
                manager.drain_jobs()
            except RuntimeError as exc:
                assert "direct I/O is pending" in str(exc)
            else:
                raise AssertionError("reset proceeded while direct I/O was pending")
            event.set()
            manager.drain_jobs()
    finally:
        _undrained.remove(entry)


def test_constructor_failure_releases_page_file_and_worker_pool(tmp_path):
    def init_base(manager, *args, **kwargs):
        manager._block_size = 8

    io = types.ModuleType("hf3fs_fuse.io")
    io.__dict__["register_fd"] = mock.Mock()
    io.__dict__["deregister_fd"] = mock.Mock()
    io.__dict__["extract_mount_point"] = mock.Mock(side_effect=OSError("mount failed"))
    package = types.ModuleType("hf3fs_fuse")
    package.__dict__["io"] = io
    with (
        mock.patch.dict(sys.modules, {"hf3fs_fuse": package, "hf3fs_fuse.io": io}),
        mock.patch.object(FileSystemTierManager, "__init__", init_base),
        mock.patch.object(FileSystemTierManager, "shutdown") as shutdown,
    ):
        try:
            HF3FSPagedExperimentalTier(None, None, "hf3fs", str(tmp_path), 16)
        except OSError as exc:
            assert "mount failed" in str(exc)
        else:
            raise AssertionError("constructor failure was not propagated")
    assert list(tmp_path.iterdir()) == []
    io.register_fd.assert_called_once()
    io.deregister_fd.assert_called_once_with(io.register_fd.call_args.args[0])
    shutdown.assert_called_once()


if __name__ == "__main__":
    test_partial_submission_defers_primary_chunk_release()
    test_observed_completions_release_quarantined_chunks()
    test_unrecoverable_drain_keeps_chunks_quarantined()
    print("DIRECT_IO_DEFERRED_RELEASE_PASS")
