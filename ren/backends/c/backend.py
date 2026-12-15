import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
import os
from typing import Any

from ren.backend import Backend
from ren.backends.python import PythonAllocator
from ren.engine.rules.rns import rns_lowerings
from ren.ir.node import Node
from ren.random import ChaChaRng

from .compiler import CCompiler
from .renderer import CRenderer


@dataclass(frozen=True, slots=True)
class CProgram:
    """Call a compiled C function with buffer pointers in signature order."""

    func: Any

    def __call__(self, args: Sequence[memoryview]) -> None:
        self.func(*(ctypes.addressof(ctypes.c_char.from_buffer(buf)) for buf in args))


class CBackend(Backend):
    renderer = CRenderer()
    call_lowering = rns_lowerings
    device = "c"

    def __init__(self) -> None:
        self._allocator = PythonAllocator()
        self.compiler = CCompiler()
        self._make_kernel_cache: dict[Node, CProgram] = {}
        # We can't allocate buffers in the constructor, so set default rng lazily
        self._default_rng: ChaChaRng | None = None

    @property
    def allocator(self) -> PythonAllocator:
        return self._allocator

    def synchronize(self) -> None:
        return None

    def finalize(self) -> None:
        return None

    def make_kernel(self, body: Node) -> CProgram:
        if (program := self._make_kernel_cache.get(body)) is None:
            sink, source = body.src
            func = getattr(self.compiler.compile(source.arg), sink.arg.name)
            func.argtypes = [ctypes.c_void_p] * len(body.arg.params)
            func.restype = None
            program = self._make_kernel_cache[body] = CProgram(func)
        return program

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
