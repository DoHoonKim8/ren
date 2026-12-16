import functools
from collections.abc import Callable
from itertools import chain
from typing import Any

from ren.container import PolyContainer
from ren.device import Device
from ren.engine import rules
from ren.engine.pattern import rewrite
from ren.ir import Node, Op
from ren.poly import Poly, _function_tracing


class function[ReturnT]:
    """Trace a graph-building Python function into reusable callable IR.

    Python runs on every call with the actual arguments. Compatible traced
    bodies share a scheduled template, with fresh bindings for each invocation.
    Non-Poly results are rebuilt from that invocation's Python result.
    """

    __name__: str

    def __init__(self, fn: Callable[..., ReturnT]):
        self.fn = fn
        functools.update_wrapper(self, fn)

    def __get__(self, obj: Any, _objtype: type | None = None):
        return self if obj is None else functools.partial(self.__call__, obj)

    def __call__(self, *args: Any, **kwargs: Any) -> ReturnT:
        arg_polys = PolyContainer.polys(args, kwargs)
        if not arg_polys:
            raise RuntimeError("ren.function: function must receive at least one Poly argument")

        actuals: list[Node] = []
        params: dict[Node, Node] = {}
        for poly in arg_polys:
            source = poly.node
            if source._device is not None and source not in params:
                params[source] = Node.param(len(actuals), source).as_ring(poly.ring, poly.domain)
                actuals.append(source if source.has_buffer_identity else source.bufferize())

        _function_tracing.append(None)
        try:
            ret = self.fn(*args, **kwargs)
        finally:
            _function_tracing.pop()
        out_polys, output_spec = PolyContainer.flatten(ret)
        if not out_polys:
            raise TypeError("ren.function: outputs must contain at least one Poly")

        parametric_root = Node.sink(*(poly.node for poly in out_polys)).substitute(params)
        if any(node.op is Op.RANDOM for node in parametric_root.toposort()):
            raise RuntimeError("ren.function: random values must be created outside the function")

        parametric_root = rewrite(parametric_root, rules.capture(actuals), bottom_up=True)
        buffers: dict[Node, Node] = {}
        stores: list[Node] = []
        device = next((value.device for value in chain(parametric_root.src, actuals) if value._device is not None), None) or Device.DEFAULT
        for source in parametric_root.src:
            if source in buffers:
                continue
            value = source.src[0] if source.op is Op.CONTIGUOUS else source
            ring = value.ring
            assert ring is not None, "function output missing ring metadata"
            output = Node.alloc(value._device or device, value._storage_size(), value.dtype).as_ring(ring, value.domain)
            dst = Node.param(len(actuals) + len(buffers), output).as_ring(ring)
            stores.append(dst.after(dst.store(value)))
            buffers[source] = output
        call = Node.sink(*stores).call(*actuals, *(output.base for output in buffers.values()))
        output_replacements: dict[int, Poly] = {}
        for poly, source in zip(out_polys, parametric_root.src, strict=True):
            if id(poly) not in output_replacements:
                output_replacements[id(poly)] = Poly(buffers[source].after(call))
        return output_spec.unflatten(output_replacements[id(poly)] for poly in out_polys)


__all__ = ["function"]
