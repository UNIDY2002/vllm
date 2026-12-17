# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-engine paged 3FS experiment. The in-memory index is not persistent."""

import logging
import multiprocessing.shared_memory
import os
import threading
import time
import uuid
from datetime import timedelta

from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager, _JobRecord

_undrained = []
logger = logging.getLogger(__name__)
_DIRECT_DRAIN_TIMEOUT_SECONDS = 10.0


class _UncertainDirectIO(OSError):
    """I/O may still touch primary chunks; keep them out of the free pool."""

    def __init__(self, completed, release_event):
        super().__init__("3FS direct I/O completion is unknown")
        self.num_succeeded = completed
        self.release_event = release_event


class _UncertainStagedIO(OSError):
    """A staging buffer or destination page may still be in use by 3FS."""


def _drain_direct_io(ring, direct, count, event, observed=()):
    """Keep buffers pinned until all prepared I/O completions are observed."""
    retained = (ring, direct, event)
    _undrained.append(retained)

    def drain():
        pending = set(range(count)).difference(observed)
        errors = 0
        while pending:
            try:
                results = ring.submit().wait(
                    min_results=1, timeout=timedelta(seconds=1)
                )
                pending.difference_update(int(result.userdata) for result in results)
                if not results:
                    time.sleep(0.1)
                errors = 0
            except Exception:
                errors += 1
                if errors == 3:
                    logger.exception(
                        "3FS I/O cannot be drained; keeping CPU chunks quarantined"
                    )
                time.sleep(0.1)
        event.set()
        _undrained.remove(retained)

    threading.Thread(target=drain, name="hf3fs-io-drain", daemon=True).start()


class _DirectPrimary:
    """Experimental direct 3FS registration of segmented CPU primary mmap."""

    def __init__(self, region, primary, mount):
        from hf3fs_fuse.io import make_iovec

        self.views = []
        self.iovs = []
        self.segments = []
        primary = primary.cast("B")
        for path, offset, length in region._segments:
            if not path.startswith("/dev/shm/") or not os.path.exists(path):
                raise ValueError("direct primary requires visible /dev/shm segments")
            view = primary[offset : offset + length]

            class Buffer:
                pass

            buffer = Buffer()
            buffer.name, buffer.buf = os.path.basename(path), view  # ty: ignore[missing-attribute]
            self.views.append((view, buffer))
            self.iovs.append(make_iovec(buffer, mount))
            self.segments.append((offset, offset + length))

    def iov_for(self, offset, length):
        for index, (begin, end) in enumerate(self.segments):
            if begin <= offset and offset + length <= end:
                return self.iovs[index][offset - begin : offset - begin + length]
        raise ValueError("CPU chunk crosses a shared-memory segment")

    def close(self):
        self.iovs.clear()
        for view, buffer in self.views:
            buffer.buf = None  # ty: ignore[missing-attribute]
            view.release()
        self.views.clear()


def _direct_paged_transfer(fd, mount, direct, offsets, pages, size, read, batch):
    from hf3fs_fuse.io import make_ioring

    ring = make_ioring(mount, min(batch, len(pages)), for_read=read, timeout=1)
    completed = 0
    try:
        for start in range(0, len(pages), batch):
            wave_pages = pages[start : start + batch]
            wave_offsets = offsets[start : start + batch]
            prepared = 0
            try:
                for idx, (page, offset) in enumerate(
                    zip(wave_pages, wave_offsets, strict=True)
                ):
                    ring.prepare(
                        direct.iov_for(offset, size), read, fd, page * size, idx
                    )
                    prepared += 1
                results = ring.submit().wait(min_results=len(wave_pages))
            except Exception as cause:
                if prepared:
                    event = threading.Event()
                    _drain_direct_io(ring, direct, prepared, event)
                    raise _UncertainDirectIO(completed, event) from cause
                raise
            expected = set(range(len(wave_pages)))
            try:
                indexed = {int(result.userdata): result.result for result in results}
            except (AttributeError, TypeError, ValueError) as cause:
                event = threading.Event()
                _drain_direct_io(ring, direct, prepared, event)
                raise _UncertainDirectIO(completed, event) from cause
            if set(indexed) != expected or len(results) != len(expected):
                # A short or malformed completion batch cannot establish that
                # every request stopped accessing the primary buffer.
                event = threading.Event()
                _drain_direct_io(ring, direct, prepared, event, set(indexed) & expected)
                raise _UncertainDirectIO(completed, event)
            for idx in range(len(wave_pages)):
                if indexed.get(idx) != size:
                    raise OSError(f"direct 3FS I/O failed for chunk {idx}")
                completed += 1
    except OSError as exc:
        exc.num_succeeded = completed  # ty: ignore[missing-attribute]
        raise
    return completed


def _paged_transfer(
    fd, mount, primary, offsets, pages, size, read, batch=16, direct=None
):
    from hf3fs_fuse.io import make_ioring, make_iovec

    batch = int(os.environ.get("VLLM_HF3FS_PAGE_BATCH", str(batch)))
    if batch < 1 or batch > 128:
        raise ValueError("invalid page batch size")
    if len(offsets) != len(pages):
        raise ValueError("CPU offsets and 3FS pages must have the same length")
    # A failed store cannot defer release of its source primary chunks through
    # JobResult. Stage writes until the tiering interface supports that lease.
    if direct is not None and pages and read:
        return _direct_paged_transfer(
            fd, mount, direct, offsets, pages, size, read, batch
        )
    profile = os.environ.get("VLLM_HF3FS_PAGE_PROFILE") == "1"
    totals = dict(setup=0.0, pack=0.0, wait=0.0, unpack=0.0)
    started = time.perf_counter()
    if not pages:
        return 0
    primary = primary.cast("B")
    shm = multiprocessing.shared_memory.SharedMemory(
        create=True, size=size * min(batch, len(pages))
    )
    ring = iov = None
    done = 0
    safe = True
    try:
        iov = make_iovec(shm, mount)
        ring = make_ioring(mount, min(batch, len(pages)), for_read=read, timeout=1)
        totals["setup"] += time.perf_counter() - started
        for start in range(0, len(pages), batch):
            wave_pages = pages[start : start + batch]
            wave_offsets = offsets[start : start + batch]
            started = time.perf_counter()
            for idx, off in enumerate(wave_offsets):
                if off < 0 or off + size > len(primary):
                    raise ValueError("invalid CPU primary offset")
                if not read:
                    shm.buf[idx * size : (idx + 1) * size] = primary[off : off + size]  # ty: ignore[invalid-assignment]
            totals["pack"] += time.perf_counter() - started
            prepared = 0
            try:
                started = time.perf_counter()
                for idx, page in enumerate(wave_pages):
                    ring.prepare(
                        iov[idx * size : (idx + 1) * size], read, fd, page * size, idx
                    )
                    prepared += 1
                results = ring.submit().wait(min_results=prepared)
                totals["wait"] += time.perf_counter() - started
            except Exception as cause:
                if prepared:
                    try:
                        drained = ring.submit().wait(min_results=prepared)
                        if {int(result.userdata) for result in drained} != set(
                            range(prepared)
                        ) or len(drained) != prepared:
                            raise OSError("incomplete 3FS drain")
                    except Exception:
                        safe = False
                        raise _UncertainStagedIO(
                            "3FS staging I/O completion is unknown"
                        ) from cause
                raise
            try:
                by_index = {int(result.userdata): result.result for result in results}
            except (AttributeError, TypeError, ValueError) as cause:
                safe = False
                raise _UncertainStagedIO("invalid 3FS completion batch") from cause
            expected = set(range(prepared))
            if set(by_index) != expected or len(results) != len(expected):
                # The ring may still access the staging area. Retain its
                # registration until a complete cancellation/drain is available.
                safe = False
                raise _UncertainStagedIO("incomplete or invalid 3FS completion batch")
            started = time.perf_counter()
            for idx, off in enumerate(wave_offsets):
                result = by_index.get(idx)
                if result != size:
                    raise OSError(f"3FS page I/O failed: {result}/{size}")
                if read:
                    primary[off : off + size] = shm.buf[idx * size : (idx + 1) * size]  # ty: ignore[not-subscriptable]
                done += 1
            totals["unpack"] += time.perf_counter() - started
    except OSError as exc:
        exc.num_succeeded = done  # ty: ignore[missing-attribute]
        raise
    finally:
        if safe:
            del ring, iov
            shm.close()
            shm.unlink()
        else:
            _undrained.append((ring, iov, shm))
        if profile:
            logger.warning(
                "HF3FS_PAGED_PROFILE read=%s chunks=%d size=%d times=%s",
                read,
                done,
                size,
                totals,
            )
    return done


class HF3FSPagedExperimentalTier(FileSystemTierManager):
    """3FS paged file + local index; for one-engine performance research only."""

    def __init__(
        self,
        offloading_spec,
        parent_ctx,
        tier_type,
        root_dir,
        paged_size_bytes=16 * 1024**3,
        **kwargs,
    ):
        from hf3fs_fuse.io import deregister_fd, extract_mount_point, register_fd

        super().__init__(offloading_spec, parent_ctx, tier_type, root_dir, **kwargs)
        self._index_lock = threading.Lock()
        self._pending_release = {}
        self._index = {}
        self._reserved = set()
        self._next_page = 0
        self._max_pages = paged_size_bytes // self._block_size
        self._data_path = os.path.join(root_dir, f"paged-{uuid.uuid4().hex}.bin")
        self._fd = None
        self._direct = None
        registered = False
        try:
            self._fd = os.open(
                self._data_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
            )
            os.ftruncate(self._fd, paged_size_bytes)
            register_fd(self._fd)
            registered = True
            self._mount = extract_mount_point(self._data_path)
            if os.environ.get("VLLM_HF3FS_DIRECT_PRIMARY") == "1":
                self._direct = _DirectPrimary(
                    offloading_spec._scheduler_mmap, self._primary_kv_view, self._mount
                )
        except Exception:
            if registered:
                try:
                    deregister_fd(self._fd)
                except Exception:
                    logger.exception("Failed to deregister 3FS page file")
            if self._fd is not None:
                try:
                    os.close(self._fd)
                    os.unlink(self._data_path)
                except OSError:
                    logger.exception("Failed to clean up 3FS page file")
            try:
                super().shutdown()
            except Exception:
                logger.exception("Failed to shut down 3FS tier after initialization")
            raise

    def lookup(self, key, req_context):
        with self._index_lock:
            return LookupResult.HIT if key in self._index else LookupResult.MISS

    def submit_store(self, job_metadata):
        jid = job_metadata.job_id
        record = self._job_records[jid] = _JobRecord(job_metadata)
        keys = list(job_metadata.keys)
        offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]

        def store_task():
            with self._index_lock:
                if any(key in self._reserved for key in keys):
                    raise RuntimeError("concurrent duplicate page store")
                missing = list(
                    dict.fromkeys(key for key in keys if key not in self._index)
                )
                if self._next_page + len(missing) > self._max_pages:
                    raise OSError("paged 3FS experiment capacity exhausted")
                pages = list(range(self._next_page, self._next_page + len(missing)))
                self._next_page += len(missing)
                self._reserved.update(missing)
                assigned = dict(zip(missing, pages, strict=True))
            try:
                offsets_by_key = {}
                for key, off in zip(keys, offsets, strict=True):
                    if key in assigned:
                        offsets_by_key.setdefault(key, off)
                io_offsets = [offsets_by_key[key] for key in missing]
                if pages:
                    _paged_transfer(
                        self._fd,
                        self._mount,
                        self._primary_kv_view,
                        io_offsets,
                        pages,
                        self._block_size,
                        False,
                        direct=self._direct,
                    )
                with self._index_lock:
                    self._index.update(assigned)
                record.transferred_blocks = len(pages)
            finally:
                with self._index_lock:
                    self._reserved.difference_update(missing)

        self._pool.enqueue_store(jid, 1, [store_task])

    def submit_load(self, job_metadata):
        jid = job_metadata.job_id
        record = self._job_records[jid] = _JobRecord(job_metadata)

        def load_task():
            try:
                materialized = self._materialize_under_lock(job_metadata)
            except Exception as exc:
                self._job_errors[jid] = exc
                raise
            if not materialized:
                return
            record.transferred_blocks = 0
            keys = list(job_metadata.keys)
            offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]
            with self._index_lock:
                pages = [self._index.get(key) for key in keys]
            if any(page is None for page in pages):
                raise OSError("3FS page missing from local index")
            try:
                record.transferred_blocks = _paged_transfer(
                    self._fd,
                    self._mount,
                    self._primary_kv_view,
                    offsets,
                    pages,
                    self._block_size,
                    True,
                    direct=self._direct,
                )
            except OSError as exc:
                record.transferred_blocks = getattr(exc, "num_succeeded", 0)
                if isinstance(exc, _UncertainDirectIO):
                    self._pending_release[jid] = exc.release_event
                raise

        self._pool.enqueue_load(jid, 1, [load_task])

    def get_finished_jobs(self):
        results = list(super().get_finished_jobs())
        for result in results:
            event = self._pending_release.pop(result.job_id, None)
            if event is not None:
                result.deferred_release = event
        return results

    def drain_jobs(self):
        """Prevent a cache reset while direct I/O may access primary chunks."""
        super().drain_jobs()
        if self._direct is None:
            return
        deadline = time.monotonic() + _DIRECT_DRAIN_TIMEOUT_SECONDS
        for entry in list(_undrained):
            if len(entry) != 3 or entry[1] is not self._direct:
                continue
            remaining = max(0.0, deadline - time.monotonic())
            if not entry[2].wait(remaining):
                raise RuntimeError("cannot reset cache while 3FS direct I/O is pending")

    def shutdown(self):
        from hf3fs_fuse.io import deregister_fd

        self.drain_jobs()
        super().shutdown()
        if self._direct is not None and not any(
            len(entry) == 3 and entry[1] is self._direct for entry in _undrained
        ):
            self._direct.close()
        if self._fd is not None:
            deregister_fd(self._fd)
            os.close(self._fd)
            self._fd = None
