from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Sequence
from typing import Any, Protocol

from ren.allocator import Allocator
from ren.buffer import Buffer
from ren.dtype import DType
from ren.engine.pattern import RuleSet
from ren.ir.node import Node
from ren.ir.op import AxisType


class Compiler(Protocol):
    def compile(self, source: str, name: str, /) -> Hashable:
        """Compile a named entry point without loading it."""
        ...


class Renderer(Hashable, Protocol):
    supported_dtypes: frozenset[DType]
    supported_special_axes: frozenset[AxisType]

    @property
    def call_lowering(self) -> RuleSet | None: ...

    @property
    def compiler(self) -> Compiler | None: ...

    def render(self, nodes: tuple[Node, ...]) -> str | None:
        """Emit source for a lowered kernel, or return None when the backend handles the SINK directly."""
        ...


class GraphRunner(Protocol):
    """Replay a LINEAR with new buffer bindings, respecting the AFTER edges between calls."""

    def __init__(self, linear: Node, bindings: list[Buffer]): ...

    def __call__(self, bindings: list[Buffer]) -> None:
        """Execute the captured graph."""
        ...

    def close(self) -> None:
        """Release any backend resources held by this runner."""
        ...


type Runtime = Callable[[Sequence[Any]], None]


class Backend(ABC):
    arch: str = ""
    graph: type[GraphRunner] | None = None

    @property
    @abstractmethod
    def allocator(self) -> Allocator: ...

    @abstractmethod
    def synchronize(self) -> None: ...

    @abstractmethod
    def finalize(self) -> None: ...

    @abstractmethod
    def runtime(self, body: Node) -> Runtime:
        """Load a program for execution with resolved runtime arguments."""
        ...


__all__ = ["Backend", "Compiler", "GraphRunner", "Renderer", "Runtime"]
