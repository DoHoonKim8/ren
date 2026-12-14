import ctypes
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, ClassVar

from ren.backend import Backend
from ren.context import DEBUG
from ren.dtype import DType, dtypes
from ren.ir import Op
from ren.ir.node import Node
from ren.random import ChaChaRng

from . import api as cuda, lowering
from .allocator import CUDAAllocator
from .compiler import CUDACompiler
from .graph import CUDAQueueGraphRunner
from .kernels import get_headers
from .queue import ComputeQueue, CopyQueue, Signal
from .renderer import CUDARenderer


_SCALAR_CTYPES: dict[DType, type[ctypes._SimpleCData]] = {dtypes.int32: ctypes.c_int, dtypes.uint64: ctypes.c_ulonglong}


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
        self.backend.compute_queue.launch(self.func, self.grid, self.block, args, self.shared_mem)


class CUDABackend(Backend):
    renderer = CUDARenderer()
    arch: str
    device: str
    graph = CUDAQueueGraphRunner
    _all_backends: ClassVar[list[CUDABackend]] = []

    def __init__(self, device: str):
        device_id = int(device.split(":")[1]) if ":" in device else 0
        self.device = device

        cuda.init(0)

        self.device_id = device_id
        self.cu_device = cuda.device_get(device_id)
        self.arch = cuda.get_arch(device_id)
        self.compiler = CUDACompiler(self.arch, headers=get_headers())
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

        # Keep compute and copy on separate queues and use one signal per queue
        # for cross-queue waits. That preserves overlap without introducing a
        # full graph dependency tracker here.
        self.compute_queue = ComputeQueue()
        self.copy_queue = CopyQueue()
        self._copy_signal = Signal()
        self._compute_signal = Signal()

        self.sm_count = cuda.device_get_sm_count(device_id)
        self._allocator = CUDAAllocator(self)
        self.call_lowering = lowering.call_lowering(self.arch)
        self._block_size_cache: dict[tuple, int] = {}
        self._make_kernel_cache: dict[Node, CUDAProgram] = {}
        # We can't allocate buffers in the constructor, so set default rng lazily
        self._default_rng: ChaChaRng | None = None
        if DEBUG >= 1:
            print(f"cuda backend init device={device} arch={self.arch}")

    @property
    def allocator(self) -> CUDAAllocator:
        return self._allocator

    def set_default_rng(self, rng: ChaChaRng):
        if not isinstance(rng, ChaChaRng):
            raise TypeError("rng must be a ChaChaRng")
        if rng.device != self.device:
            raise ValueError(f"RNG device mismatch: {rng.device} != {self.device}")
        self._default_rng = rng

    def default_rng(self) -> ChaChaRng:
        if self._default_rng is None:
            self.set_default_rng(ChaChaRng(self.device, os.urandom(ChaChaRng.seed_size)))
        assert self._default_rng is not None
        return self._default_rng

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

    def synchronize(self) -> None:
        cuda.ctx_set_current(self.context)
        self.compute_queue.synchronize()
        self.copy_queue.synchronize()

    def finalize(self) -> None:
        try:
            cuda.ctx_set_current(self.context)
            self.synchronize()
            self.allocator.free_cache()
            self.allocator.free_staging()
            # Close queue-owned handles before releasing the device's primary
            # context reference.
            self._copy_signal.close()
            self._compute_signal.close()
            self.compute_queue.close()
            self.copy_queue.close()
            cuda.primary_ctx_release(self.cu_device)
        except Exception:
            pass
        if self in CUDABackend._all_backends:
            CUDABackend._all_backends.remove(self)

    def make_kernel(self, body: Node) -> CUDAProgram:
        if (launch := self._make_kernel_cache.get(body)) is None:
            if body.op is not Op.PROGRAM:
                raise ValueError(f"CUDA runs PROGRAM bodies, got {body.op}; compile_linear lowers a scheduled LINEAR to them")
            info = body.arg
            sink, source = body.src
            func = self._compile(source.arg, sink.arg.name)
            grid, block = self._launch_dims(func, info.threads, info.shared_mem) if info.threads else (info.global_size, info.local_size)
            argtypes = tuple(_SCALAR_CTYPES[p.dtype] if p.is_scalar_param else ctypes.c_void_p for p in info.params)
            launch = self._make_kernel_cache[body] = CUDAProgram(func, grid, block, info.shared_mem, self, argtypes)
        return launch

    @cache
    def _compile(self, source: str, name: str) -> Any:
        cubin, lowered_name = self.compiler.compile(source, f"&{name}")
        # A module belongs to the context it is loaded into.
        cuda.ctx_set_current(self.context)
        func = cuda.module_get_function(cuda.module_load_data(cubin), lowered_name)

        if DEBUG >= 1:
            print(f"compiled kernel: name={name} lowered={lowered_name.decode()}")
        if DEBUG >= 2:
            print(source)

        return func


__all__ = ["CUDABackend"]
