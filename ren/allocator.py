from dataclasses import dataclass


@dataclass(frozen=True, eq=True)
class BufferSpec:
    """Per-allocation options for buffers."""

    host: bool = False
    nolru: bool = False  # bypass LRU cache — free immediately


class Allocator[Handle]:
    supports_transfer: bool = False

    def alloc(self, nbytes: int, options: BufferSpec = BufferSpec()) -> Handle:
        assert nbytes > 0, f"alloc size must be positive, got {nbytes}"
        return self._alloc(nbytes, options)

    def free(self, buf: Handle, nbytes: int, options: BufferSpec = BufferSpec()) -> None:
        pass

    def copyin(self, buf: Handle, src: memoryview) -> None:
        self._copyin(buf, src)

    def copyout(self, dest: memoryview, buf: Handle) -> None:
        self._copyout(dest, buf)

    def as_buffer(self, buf: Handle, nbytes: int) -> memoryview:
        """
        Return a host-accessible bytes view of `buf`.

        Backends that support zero-copy host views may override this.
        """
        host = memoryview(bytearray(nbytes))
        self.copyout(host, buf)
        return host

    def transfer(self, dest: Handle, src: Handle, size: int, src_dev, dest_dev) -> None:
        raise NotImplementedError()

    def offset(self, buf: Handle, size: int, offset: int) -> Handle:
        return self._offset(buf, size, offset)

    def _alloc(self, nbytes: int, options: BufferSpec) -> Handle:
        raise NotImplementedError()

    def _copyin(self, buf: Handle, src: memoryview) -> None:
        raise NotImplementedError()

    def _copyout(self, dest: memoryview, buf: Handle) -> None:
        raise NotImplementedError()

    def _offset(self, buf: Handle, size: int, offset: int) -> Handle:
        return buf
