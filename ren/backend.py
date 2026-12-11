from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from ren.allocator import Allocator
from ren.buffer import Buffer
from ren.dtype import DType
from ren.ir.node import Node
from ren.random import ChaChaRng


class Renderer(Protocol):
    supported_dtypes: frozenset[DType]


class GraphRunner(Protocol):
    """Protocol for backend-specific runners over execution DAGs."""

    def __init__(self, linear: Node, bindings: list[Buffer]): ...

    def __call__(self, bindings: list[Buffer]) -> None:
        """Execute the captured graph/queue schedule."""
        ...

    def close(self) -> None:
        """Release any backend resources held by this runner."""
        ...


class Backend(ABC):
    graph: type[GraphRunner] | None = None

    @property
    @abstractmethod
    def renderer(self) -> Renderer: ...

    @property
    @abstractmethod
    def allocator(self) -> Allocator: ...

    @abstractmethod
    def synchronize(self) -> None: ...

    @abstractmethod
    def finalize(self) -> None: ...

    @abstractmethod
    def default_rng(self) -> ChaChaRng: ...

    @abstractmethod
    def set_default_rng(self, rng: ChaChaRng): ...

    @abstractmethod
    def make_kernel(self, ast: Node) -> Callable[[Sequence[Any]], None]:
        """Build a lowered compute SINK into a kernel that takes resolved runtime arguments."""
        ...


__all__ = ["Backend", "GraphRunner", "Renderer"]
