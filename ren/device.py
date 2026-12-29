import atexit
import functools
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Dict, NewType, TYPE_CHECKING, TypeGuard, overload

from ren.context import DEBUG, DEV

if TYPE_CHECKING:
    from ren.backend import Backend, Renderer
    from ren.backends.cuda.backend import CUDABackend


CUDADevice = NewType("CUDADevice", str)


@dataclass(frozen=True, slots=True)
class Target:
    """The device family and architecture used to compile a program."""

    device: str
    arch: str = ""

    @staticmethod
    @functools.cache
    def parse(value: str) -> Target:
        match value.strip().lower().split(":"):
            case ["cpu"]:
                return Target("python")
            case ["" | "python" | "c" | "cuda" as device]:
                return Target(device)
            case ["cuda", arch] if arch.startswith("sm_"):
                return Target("cuda", arch)
        raise ValueError(f"Invalid DEV {value!r}. Expected python, c, cuda or cuda:sm_<arch>. Select a GPU with CUDA_VISIBLE_DEVICES.")


class _DeviceRegistry:
    """
    Global registry mapping device strings (\"python\", \"cuda:0\", ...) to Backend instances.
    Backends are created lazily on first access.
    """

    def __init__(self) -> None:
        self._backends: Dict[str, Backend] = {}
        self._scoped_default: ContextVar[str | None] = ContextVar("ren_scoped_device", default=None)

    @property
    def DEFAULT(self) -> str:
        """Canonical name of the default device."""
        return self._override or self._select_device

    @property
    def _override(self) -> str | None:
        """Explicit device from the current scope or DEV, without detection."""
        name = self._scoped_default.get() or Target.parse(DEV.value).device
        return self._canonicalize(name) if name else None

    @functools.cached_property
    def _select_device(self) -> str:
        try:
            from ren.backends.cuda import api as cuda
        except ModuleNotFoundError as e:
            if e.name not in ("cuda", "cuda.bindings"):
                raise
        else:
            if cuda.is_available():
                return "cuda:0"
        from ren.backends.c.compiler import CCompiler

        device = "c" if CCompiler().is_available() else "python"
        if DEBUG >= 1:
            print(f"CUDA unavailable; using {device}")
        return device

    @contextmanager
    def scope(self, device: str) -> Generator[None]:
        """Temporarily use ``device`` as the default in the current execution context."""
        with self._scoped_default.set(self._canonicalize(device)):
            yield

    def canonicalize(self, device: str | None) -> str:
        """Canonicalize a device string, using DEFAULT if None."""
        return self._canonicalize(device) if device is not None else self.DEFAULT

    @property
    def default(self) -> Backend:
        """Backend instance for the default device."""
        return self[self.DEFAULT]

    @functools.cache  # this class is a singleton
    def _canonicalize(self, name: str) -> str:
        lower = name.strip().lower()
        if lower in ("cpu", "python"):
            return "python"
        if lower == "c":
            return "c"
        backend, _, index = lower.partition(":")
        if backend == "cuda" and (not index or (index.isascii() and index.isdecimal())):
            return f"cuda:{int(index or '0')}"
        raise ValueError(f"Invalid device {name!r}: expected 'python', 'cpu', 'c', or 'cuda[:index]' with a non-negative integer index")

    def is_cuda(self, name: str) -> TypeGuard[CUDADevice]:
        """Whether a device name selects CUDA, without opening the device."""
        try:
            return self._canonicalize(name).startswith("cuda:")
        except ValueError:
            return False

    @overload
    def __getitem__(self, name: CUDADevice) -> CUDABackend: ...

    @overload
    def __getitem__(self, name: str) -> Backend: ...

    def __getitem__(self, name: str) -> Backend:
        key = self._canonicalize(name)
        if key not in self._backends:
            self._backends[key] = self._create_backend(key)
            if DEBUG >= 1:
                print(f"backend created: device={key}")
        return self._backends[key]

    def target_for(self, name: str) -> Target:
        """Use the configured target for this device family or query the selected device."""
        device = self._canonicalize(name)
        family = device.partition(":")[0]
        target = Target.parse(DEV.value)
        if target.device == family and target.arch:
            return target
        return Target(family, self[device].arch)

    def renderer_for(self, name: str) -> Renderer:
        target = self.target_for(name)
        if target.device == "cuda":
            from ren.backends.cuda.renderer import cuda_renderer

            return cuda_renderer(target.arch, debug=DEBUG >= 1)
        if target.device == "c":
            from ren.backends.c.renderer import renderer
        else:
            from ren.backends.python import renderer

        return renderer

    def _create_backend(self, key: str) -> Backend:
        if key == "python":
            from ren.backends.python import PythonBackend

            return PythonBackend()
        if key == "c":
            from ren.backends.c.backend import CBackend

            return CBackend()
        try:
            # Lazy import to avoid importing CUDA bindings unless needed.
            from ren.backends.cuda.backend import CUDABackend
        except ModuleNotFoundError as e:
            raise RuntimeError(f"CUDA device {key!r} is not available") from e

        return CUDABackend(key)


Device = _DeviceRegistry()

# Finalize all opened devices before Python starts tearing down modules
atexit.register(lambda: [Device._backends[k].finalize() for k in list(Device._backends.keys())])
