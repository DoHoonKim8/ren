from typing import Any
import sys

from ren.allocator import BufferSpec
from ren.device import Device
from ren.context import MAX_BUFFER_SIZE


# Parts of Ren's buffer implementation are adapted from tinygrad's Buffer.
class Buffer:
    __slots__ = ("device", "nbytes", "options", "_buf", "_base", "offset", "__weakref__")

    _buf: Any
    _base: Buffer | None
    offset: int  # byte offset within base

    def __init__(self, device: str, nbytes: int, options: BufferSpec = BufferSpec(), *, base: Buffer | None = None, offset: int = 0):
        self._buf = None
        self.device = Device.canonicalize(device)
        self.nbytes = nbytes
        self.options = options
        if base is not None:
            assert base._base is None, "base can't have a base"
            assert self.device == base.device, "base must have the same device"
        self._base = base
        self.offset = offset

    @property
    def _allocator(self):
        return Device[self.device].allocator

    @property
    def base(self) -> Buffer:
        return self._base if self._base is not None else self

    def is_initialized(self) -> bool:
        if self._base is not None:
            return self._base.is_initialized() and self._buf is not None
        return self._buf is not None

    def is_allocated(self) -> bool:
        if self._base is not None:
            return self._base.is_allocated()
        return self._buf is not None

    def ensure_allocated(self) -> Buffer:
        if self._base is not None:
            self._base.ensure_allocated()
            if self._buf is None:
                self._buf = self._allocator.offset(self._base._buf, self.nbytes, self.offset)
            return self
        return self.allocate() if not self.is_initialized() else self

    def allocate(self, opaque=None) -> Buffer:
        assert self._base is None, "can't allocate a view buffer"
        assert self._buf is None, "can't allocate already allocated buffer"
        if MAX_BUFFER_SIZE > 0 and self.nbytes > MAX_BUFFER_SIZE:
            raise RuntimeError(f"buffer of {self.nbytes} bytes is too large")

        self._buf = opaque if opaque is not None else self._allocator.alloc(self.nbytes, self.options)
        return self

    def deallocate(self):
        assert self._buf is not None, "buffer must be allocated to deallocate"
        if self._base is None:
            self._allocator.free(self._buf, self.nbytes, self.options)
        del self._buf

    # Adapted from tinygrad's suppress_finalizing.
    def __del__(self):
        """Release storage, suppressing common errors during Python shutdown."""
        try:
            if self._buf is not None:
                self.deallocate()
        except RuntimeError, AttributeError, TypeError, ImportError:
            if not sys.is_finalizing():
                raise

    def copy_from(self, src: Buffer) -> Buffer:
        """Transfer directly between devices of the same type when supported, otherwise copy through host memory."""
        assert self.nbytes == src.nbytes, f"size mismatch, {self.nbytes=} != {src.nbytes=}"
        if self._allocator.supports_transfer and self.device.partition(":")[0] == src.device.partition(":")[0]:
            self.ensure_allocated()
            src.ensure_allocated()
            self._allocator.transfer(self._buf, src._buf, self.nbytes, Device[src.device], Device[self.device])
            return self
        return self.copyin(src.as_buffer())

    def copyin(self, mv: memoryview) -> Buffer:
        """
        Copy data from a host memoryview into this buffer.
        """
        assert len(mv) * mv.itemsize == self.nbytes, f"size mismatch, {len(mv)=}, {mv.itemsize=} != {self.nbytes=}"
        if self._base is not None and self.device == "python":
            self._base.ensure_allocated()
            base_mv = self._base.as_buffer()
            base_mv[self.offset : self.offset + self.nbytes] = mv
        else:
            self.ensure_allocated()
            self._allocator.copyin(self._buf, mv)
        return self

    def copyout(self, mv: memoryview) -> memoryview:
        """
        Copy data from this buffer into a host memoryview.
        """
        assert len(mv) * mv.itemsize == self.nbytes, f"size mismatch, {len(mv)=}, {mv.itemsize=} != {self.nbytes=}"
        if self._base is not None and self.device == "python":
            self._base.ensure_allocated()
            base_mv = self._base.as_buffer()
            mv[:] = base_mv[self.offset : self.offset + self.nbytes]
        else:
            self.ensure_allocated()
            self._allocator.copyout(mv, self._buf)
        return mv

    def as_buffer(self) -> memoryview:
        """
        Return a raw memoryview over the underlying storage.
        """
        # Ensure backing storage is materialized before taking a view.
        self.ensure_allocated()
        assert self._buf is not None, "buffer must be allocated to create a view"
        return self._allocator.as_buffer(self._buf, self.nbytes)

    def view(self, nbytes: int, offset: int) -> Buffer:
        """View nbytes starting at a byte offset relative to this buffer."""
        assert offset >= 0 and nbytes >= 0 and offset + nbytes <= self.nbytes, "invalid buffer view range"
        return Buffer(self.device, nbytes, self.options, base=self.base, offset=self.offset + offset)
