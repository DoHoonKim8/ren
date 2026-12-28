import ctypes
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, ClassVar

from ren.backend import Backend
from ren.backends.native import kernel_argtypes
from ren.context import DEBUG
from ren.ir.node import Node

from . import api as cuda
from .allocator import CUDAAllocator
from .graph import CUDAGraphRunner


@dataclass(frozen=True)
class CUDAProgram:
    """A compiled CUDA function and its launch configuration."""

    func: Any
    grid: tuple[int, ...]
    block: tuple[int, ...]
    shared_mem: int
    backend: CUDABackend
    argtypes: tuple[type[ctypes._SimpleCData], ...]

    def args(self, values: Sequence[int]) -> list[Any]:
        """Build fresh argument cells for one CUDA launch."""
        return [ctype(int(value)) for ctype, value in zip(self.argtypes, values, strict=True)]

    def __call__(self, values: Sequence[int]) -> None:
        args = self.args(values)
        cuda.ctx_set_current(self.backend.context)
        cuda.launch_kernel(self.func, self.grid, self.block, args, self.backend.stream, self.shared_mem)


class CUDABackend(Backend):
    device: str
    graph = CUDAGraphRunner
    _all_backends: ClassVar[list[CUDABackend]] = []
    _graphs: ClassVar[weakref.WeakSet[CUDAGraphRunner]] = weakref.WeakSet()

    def __init__(self, device: str):
        device_id = int(device.split(":")[1]) if ":" in device else 0
        self.device = device

        cuda.init(0)

        self.device_id = device_id
        self.cu_device = cuda.device_get(device_id)
        self.arch = cuda.get_arch(device_id)
        self.context = cuda.ctx_create(self.cu_device)

        cuda.ctx_set_current(self.context)

        # Enable peer access against already-open CUDA backends so inter-device
        # copies can use direct device pointers when the hardware supports it.
        for other in CUDABackend._all_backends:
            if cuda.device_can_access_peer(self.device_id, other.device_id):
                cuda.ctx_set_current(other.context)
                cuda.ctx_enable_peer_access(self.context)
                cuda.ctx_set_current(self.context)
                cuda.ctx_enable_peer_access(other.context)
                if DEBUG >= 2:
                    print(f"P2P enabled: {device} <-> {other.device}")

        CUDABackend._all_backends.append(self)

        self.stream = cuda.stream_create()
        self._peer_event = cuda.event_create()
        self.sm_count = cuda.device_get_sm_count(device_id)
        self._allocator = CUDAAllocator(self)
        self._block_size_cache: dict[tuple, int] = {}
        self._make_kernel_cache: dict[Node, CUDAProgram] = {}
        if DEBUG >= 1:
            print(f"cuda backend init device={device} arch={self.arch}")

    @property
    def allocator(self) -> CUDAAllocator:
        return self._allocator

    def _launch_dims(self, func: Any, size: int, shared_mem: int) -> tuple[tuple[int], tuple[int]]:
        block_hint = self._get_optimal_block_size(func, shared_mem)
        grid_hint = (size + block_hint - 1) // block_hint
        waves = (grid_hint + self.sm_count - 1) // self.sm_count
        # decrease the block size to try to launch full waves
        denom = 32 * waves * self.sm_count
        warps_per_block = (size + denom - 1) // denom
        block_hint_2 = 32 * warps_per_block
        # stalls tend to increase below 4 warps / sm
        block = max(min(block_hint, 128), block_hint_2)
        grid = (size + block - 1) // block
        return (grid,), (block,)

    def _get_optimal_block_size(self, func: Any, shared_mem_bytes: int) -> int:
        cache_key = (id(func), shared_mem_bytes)
        if cache_key in self._block_size_cache:
            return self._block_size_cache[cache_key]

        _, block = cuda.occupancy_max_potential_block_size(func, shared_mem_bytes)
        self._block_size_cache[cache_key] = block
        if DEBUG >= 2:
            print(f"occupancy: block={block} smem={shared_mem_bytes}")
        return block

    def wait_for(self, other: CUDABackend) -> None:
        """Order this device's next operation after the work already submitted to the peer."""
        cuda.ctx_set_current(other.context)
        cuda.event_record(other._peer_event, other.stream)
        cuda.ctx_set_current(self.context)
        cuda.stream_wait_event(self.stream, other._peer_event)

    def synchronize(self) -> None:
        cuda.ctx_set_current(self.context)
        cuda.stream_synchronize(self.stream)

    def finalize(self) -> None:
        # Peer copies can use both contexts. Close all graphs before releasing either one.
        for graph in list(self._graphs):
            graph.close()
        try:
            self.synchronize()
            self.allocator.free_cache()
            self.allocator.free_staging()
            cuda.event_destroy(self._peer_event)
            cuda.stream_destroy(self.stream)
            cuda.primary_ctx_release(self.cu_device)
        except Exception:
            pass
        if self in CUDABackend._all_backends:
            CUDABackend._all_backends.remove(self)

    def make_kernel(self, body: Node) -> CUDAProgram:
        if (launch := self._make_kernel_cache.get(body)) is None:
            info = body.arg
            _, _, binary = body.src
            func = self.function(*binary.arg)
            grid, block = self._launch_dims(func, info.threads, info.shared_mem) if info.threads else (info.global_size, info.local_size)
            launch = self._make_kernel_cache[body] = CUDAProgram(func, grid, block, info.shared_mem, self, kernel_argtypes(info.params))
        return launch

    @cache
    def function(self, cubin: bytes, name: bytes) -> Any:
        """Load a compiled entry point into this device's CUDA context."""
        cuda.ctx_set_current(self.context)
        return cuda.module_get_function(cuda.module_load_data(cubin), name)


__all__ = ["CUDABackend"]
