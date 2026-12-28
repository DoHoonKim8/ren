import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
import tempfile
from typing import Any

from ren.allocator import HostAllocator
from ren.backend import Backend
from ren.backends.native import kernel_argtypes
from ren.ir.node import Node


@dataclass(frozen=True, slots=True)
class CProgram:
    """Call a compiled C function with buffer pointers and scalars in signature order."""

    func: Any

    def __call__(self, args: Sequence[memoryview | int]) -> None:
        self.func(*(arg if isinstance(arg, int) else ctypes.addressof(ctypes.c_char.from_buffer(arg)) for arg in args))


class CBackend(Backend):
    device = "c"

    def __init__(self) -> None:
        self._allocator = HostAllocator()

    @property
    def allocator(self) -> HostAllocator:
        return self._allocator

    def synchronize(self) -> None:
        return None

    def finalize(self) -> None:
        return None

    @cache
    def runtime(self, body: Node) -> CProgram:
        sink, _, binary = body.src
        func = getattr(self._library(binary.arg), sink.arg.name)
        func.argtypes = kernel_argtypes(body.arg.params)
        func.restype = None
        return CProgram(func)

    @staticmethod
    @cache
    def _library(binary: bytes) -> ctypes.CDLL:
        with tempfile.NamedTemporaryFile(suffix=".so") as f:
            f.write(binary)
            f.flush()
            return ctypes.CDLL(f.name)
