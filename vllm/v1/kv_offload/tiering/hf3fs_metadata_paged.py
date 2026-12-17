# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental single-writer 3FS page tier using HF3FS metadata service.

The upstream metadata service is in-memory and has no crash recovery or page
eviction. Multiple independent writers require a stronger reservation protocol.
"""

import hashlib
import logging
import os
import threading

from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_metadata_server import (
    Hf3fsGlobalMetadataClient,
)
from vllm.v1.kv_offload.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.base import (
    LookupResult,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager, _JobRecord
from vllm.v1.kv_offload.tiering.hf3fs_paged import (
    HF3FSPagedExperimentalTier,
    _paged_transfer,
    _UncertainDirectIO,
    _UncertainStagedIO,
)

logger = logging.getLogger(__name__)


class _MetadataLookup(AsyncLookupManager):
    def __init__(self, url, tier_type, encode_key):
        self.client = Hf3fsGlobalMetadataClient(url)
        self.encode_key = encode_key
        super().__init__(tier_type)

    def batch_lookup(self, keys, req_context):
        return self.client.batch_key_exists([self.encode_key(key) for key in keys])


class HF3FSMetadataPagedTier(HF3FSPagedExperimentalTier):
    """Paged 3FS tier with upstream metadata service; one writer per namespace."""

    def __init__(
        self,
        offloading_spec,
        parent_ctx,
        tier_type,
        root_dir,
        metadata_url="http://127.0.0.1:18000",
        **kwargs,
    ):
        parallel = offloading_spec.config.parallel
        if parallel.world_size != 1 or parallel.data_parallel_size != 1:
            raise ValueError(
                "HF3FS metadata paged tier currently requires a single worker"
            )
        from hf3fs_fuse.io import deregister_fd, extract_mount_point, register_fd

        super().__init__(offloading_spec, parent_ctx, tier_type, root_dir, **kwargs)
        registered = True
        created = True  # The parent's temporary file is unique to this client.
        try:
            assert self._fd is not None
            deregister_fd(self._fd)
            registered = False
            os.close(self._fd)
            self._fd = None
            os.unlink(self._data_path)
            created = False
            self._rank = offloading_spec.config.parallel.rank
            root_id = hashlib.sha256(os.path.abspath(root_dir).encode()).hexdigest()[
                :16
            ]
            self._namespace = (
                f"{os.path.basename(self.file_mapper.base_path)}-{root_id}"
            )
            self._metadata_url = metadata_url
            self._thread_clients = threading.local()
            self._writer_lock = threading.Lock()
            self._lookup_manager.shutdown()
            self._lookup_manager = _MetadataLookup(
                metadata_url, tier_type, self._encode_key
            )
            client = Hf3fsGlobalMetadataClient(metadata_url)
            client.initialize(self._rank, self._max_pages, role="worker")
            self._data_path = os.path.join(
                root_dir, f"{self._namespace}-rank-{self._rank}.bin"
            )
            try:
                self._fd = os.open(
                    self._data_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
                )
                created = True
                os.ftruncate(self._fd, self._max_pages * self._block_size)
            except FileExistsError:
                self._fd = os.open(self._data_path, os.O_RDWR)
                if os.fstat(self._fd).st_size != self._max_pages * self._block_size:
                    raise ValueError(
                        "shared 3FS page file has incompatible capacity"
                    ) from None
            register_fd(self._fd)
            registered = True
            self._mount = extract_mount_point(self._data_path)
        except Exception:
            if registered:
                try:
                    deregister_fd(self._fd)
                except Exception:
                    logger.exception("Failed to deregister 3FS page file")
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    logger.exception("Failed to close 3FS page file")
                self._fd = None
            if created:
                try:
                    os.unlink(self._data_path)
                except OSError:
                    logger.exception("Failed to remove incomplete 3FS page file")
            if self._direct is not None:
                try:
                    self._direct.close()
                except Exception:
                    logger.exception("Failed to release 3FS primary registration")
            try:
                FileSystemTierManager.shutdown(self)
            except Exception:
                logger.exception("Failed to shut down 3FS tier after initialization")
            raise

    def _encode_key(self, key):
        group = get_offload_group_idx(key)
        block_hash = get_offload_block_hash(key).hex()
        return f"{self._namespace}:g{group}:{block_hash}"

    def _thread_client(self):
        client = getattr(self._thread_clients, "client", None)
        if client is None:
            client = Hf3fsGlobalMetadataClient(self._metadata_url)
            self._thread_clients.client = client
        return client

    def lookup(self, key, req_context):
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    def submit_store(self, job_metadata):
        jid = job_metadata.job_id
        record = self._job_records[jid] = _JobRecord(job_metadata)
        keys = list(job_metadata.keys)
        offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]

        def store_task():
            # The upstream metadata allocator does not serialize unconfirmed
            # reservations for independent writers; this lock covers one engine.
            with self._writer_lock:
                client = self._thread_client()
                encoded = [self._encode_key(key) for key in keys]
                existing = client.batch_key_exists(encoded)
                # A batch can contain the same content-addressed block more
                # than once. Reserve and write just one page for each key.
                missing = {}
                for key, off, exists in zip(encoded, offsets, existing, strict=True):
                    if not exists:
                        missing.setdefault(key, off)
                new = list(missing.items())
                if new:
                    assigned = dict(
                        client.allocate_pages_for_keys(
                            self._rank, [(key, "") for key, _ in new]
                        )
                    )
                    pages = [assigned[key] for key, _ in new]
                    if any(page < 0 for page in pages):
                        allocated = [page for page in pages if page >= 0]
                        if allocated:
                            client.confirm_write_for_keys(self._rank, [], allocated)
                        raise OSError("3FS metadata page capacity exhausted")
                    try:
                        _paged_transfer(
                            self._fd,
                            self._mount,
                            self._primary_kv_view,
                            [off for _, off in new],
                            pages,
                            self._block_size,
                            False,
                            direct=self._direct,
                        )
                    except _UncertainStagedIO:
                        # Reuse would race with a write whose completion is unknown.
                        raise
                    except Exception:
                        try:
                            client.confirm_write_for_keys(self._rank, [], pages)
                        except Exception:
                            logger.exception(
                                "Failed to release 3FS pages after store failure"
                            )
                        raise
                    client.confirm_write_for_keys(
                        self._rank,
                        list(zip([key for key, _ in new], pages, strict=True)),
                    )
                record.transferred_blocks = len(new)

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
            client = self._thread_client()
            pages = client.get_key_locations(
                self._rank, [self._encode_key(key) for key in keys]
            )
            if len(pages) != len(keys) or any(
                page is None or page < 0 for page in pages
            ):
                raise OSError("3FS metadata page lookup failed")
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
