from unittest.mock import Mock, call
from typing import assert_type

import pytest

pytest.importorskip("cuda.bindings")

from ren.allocator import BufferSpec
from ren.backends.cuda import api as cuda
from ren.backends.cuda.allocator import CUDAAllocator
from ren.backends.cuda.backend import CUDABackend


@pytest.mark.requires_cuda
def test_backend_allocator(cuda_device: CUDABackend):
    allocator = assert_type(cuda_device.allocator, CUDAAllocator)
    assert allocator.backend is cuda_device


@pytest.fixture
def allocator() -> CUDAAllocator:
    allocator = CUDAAllocator.__new__(CUDAAllocator)
    allocator.backend = CUDABackend.__new__(CUDABackend)
    allocator.backend.context = object()
    allocator._cache = {}
    return allocator


def test_cache_hit_does_not_set_cuda_context(monkeypatch, allocator):
    cached = 64
    allocator.free(cached, 64)
    set_current = Mock()
    monkeypatch.setattr(cuda, "ctx_set_current", set_current)

    assert allocator.alloc(64) == cached
    set_current.assert_not_called()


def test_cache_reuse_order_is_independent_of_release_order(allocator):
    for address in (64, 128, 192):
        allocator.free(address, 64)
    first = [allocator.alloc(64) for _ in range(3)]
    for address in first:
        allocator.free(address, 64)
    second = [allocator.alloc(64) for _ in range(3)]
    assert second == first
    for address in reversed(second):
        allocator.free(address, 64)
    assert [allocator.alloc(64) for _ in range(3)] == first


def test_cache_miss_allocates_in_cuda_context(monkeypatch, allocator):
    allocated = object()
    set_current = Mock()
    mem_alloc = Mock(return_value=allocated)
    monkeypatch.setattr(cuda, "ctx_set_current", set_current)
    monkeypatch.setattr(cuda, "mem_alloc", mem_alloc)

    assert allocator.alloc(64) is allocated
    set_current.assert_called_once_with(allocator.backend.context)
    mem_alloc.assert_called_once_with(64)


def test_nolru_allocation_bypasses_cache(monkeypatch, allocator):
    cached = 64
    allocated = object()
    allocator.free(cached, 64)
    set_current = Mock()
    mem_alloc = Mock(return_value=allocated)
    monkeypatch.setattr(cuda, "ctx_set_current", set_current)
    monkeypatch.setattr(cuda, "mem_alloc", mem_alloc)

    assert allocator.alloc(64, BufferSpec(nolru=True)) is allocated
    assert allocator.alloc(64) == cached
    set_current.assert_called_once_with(allocator.backend.context)
    mem_alloc.assert_called_once_with(64)


def test_pinned_host_memory_free(monkeypatch, allocator):
    mem_host_free, mem_free = Mock(), Mock()
    monkeypatch.setattr(cuda, "mem_host_free", mem_host_free)
    monkeypatch.setattr(cuda, "mem_free", mem_free)

    allocator.free(64, 32, BufferSpec(host=True))
    allocator.free(128, 32, BufferSpec(host=True, nolru=True))
    mem_host_free.assert_called_once_with(128)

    allocator.free_cache()
    assert mem_host_free.call_args_list == [call(128), call(64)]
    mem_free.assert_not_called()


def test_allocation_failure_frees_cache_and_retries(monkeypatch, allocator):
    cached = 32
    allocated = object()
    allocator.free(cached, 32)
    mem_alloc = Mock(side_effect=[MemoryError, allocated])
    mem_free = Mock()
    monkeypatch.setattr(cuda, "ctx_set_current", Mock())
    monkeypatch.setattr(cuda, "mem_alloc", mem_alloc)
    monkeypatch.setattr(cuda, "mem_free", mem_free)

    assert allocator.alloc(64) is allocated
    assert mem_alloc.call_count == 2
    mem_free.assert_called_once_with(cached)
