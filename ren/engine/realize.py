from collections import deque
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any, Protocol

from ren.backend import GraphRunner
from ren.buffer import Buffer
from ren.context import DEBUG, GRAPH
from ren.device import Device
from ren.engine.codegen import lower_calls
from ren.engine.compile import compile_programs
from ren.engine.deps import add_dependencies
from ren.engine.memory import plan_memory
from ren.ir import Op
from ren.ir.call import buffer_bindings, program_bindings
from ren.ir.node import Node
from ren.prof import trace


def resolve_buffer(node: Node, bindings: Sequence[Buffer]) -> Buffer:
    """Resolve a concrete or positional buffer expression."""
    if node.op is Op.PARAM:
        if node.arg.slot >= len(bindings):
            raise RuntimeError(f"missing execution buffer for parameter {node.arg.slot}")
        source = bindings[node.arg.slot]
        if node.device != source.device or node.size * node.dtype.itemsize != source.nbytes:
            raise ValueError(f"execution buffer {node.arg.slot} does not match its parameter")
        return source
    if node.op in {Op.AS_RING, Op.AFTER}:
        return resolve_buffer(node.src[0], bindings)
    if node.op is Op.BUFFER_VIEW:
        if node.storage_base.op is Op.BUFFER:
            return node.buffer
        return node.bind_view(resolve_buffer(node.src[0], bindings))
    if node.op is Op.BUFFER:
        return node.buffer
    if node.op is Op.ALLOC:
        raise RuntimeError("allocation has no storage yet; link the LINEAR before execution")
    raise TypeError(f"expected buffer binding, got {node.op}")


def call_buffers(call: Node, bindings: Sequence[Buffer] = ()) -> list[Buffer]:
    """Resolve the storage operands of a CALL."""
    return [src.buffer if src.op is Op.BUFFER else resolve_buffer(src, bindings) for _, src in buffer_bindings(call)]


def call_args(call: Node, get_buffer: Callable[[Node], Buffer]) -> list[Any]:
    """Resolve the operands passed to a compute kernel."""
    return [resolve_scalar(src) if param.is_scalar_param else get_buffer(src).ensure_allocated()._buf for param, src in program_bindings(call)]


def resolve_scalar(node: Node) -> int:
    if node.op in {Op.CONST, Op.CAST} and (value := node.const_val) is not None:
        return value
    raise TypeError(f"expected a scalar constant, got {node.op}")


class _Capture(Protocol):
    def add_export(self, body: Node, bindings: tuple[Node, ...]) -> None: ...


capturing: list[_Capture] = []


def bind_alloc(alloc: Node) -> Node:
    """Give this allocation its own buffer."""
    return Node.new_buffer(alloc.device, alloc.size, alloc.dtype)


def bind_extern(node: Node, bindings: Sequence[Node]) -> Node | None:
    if node.op is not Op.EXTERN:
        return None
    i = node.arg.slot
    if not 0 <= i < len(bindings) or bindings[i].storage_base.op not in {Op.BUFFER, Op.EXTERN} or bindings[i].as_extern(i) is not node:
        raise ValueError(f"missing or incompatible buffer for external slot {i}")
    return bindings[i]


@cache
def _bind_table(table: Node, device: str) -> Node:
    """Share each table across calls and independent links on the same device."""
    data = memoryview(table.arg)
    buf = Buffer(device, data.nbytes)
    if device == "python":
        buf.allocate(opaque=data)
    else:
        buf.copyin(data)
    return Node.from_buffer(buf, table.dtype)


def link_linear(linear: Node, bindings: Sequence[Node] = ()) -> Node:
    """Bind externals and arenas once per link, and tables on each consuming device."""
    allocate = cache(bind_alloc)

    @cache
    def operand(src: Node, device: str) -> Node:
        def bind(node: Node) -> Node | None:
            if node.op is Op.ALLOC:
                return allocate(node)
            if node.op is Op.TABLE:
                return _bind_table(node, device)
            return bind_extern(node, bindings)

        return src.map(bind)

    def link(call: Node) -> Node | None:
        if call.op is not Op.CALL:
            return None
        device = call.device
        return call.body.call(*(operand(src, device) for src in call.inputs))

    return linear.map(link)


def _graph_for(linear: Node) -> type[GraphRunner] | None:
    if not GRAPH or not linear.src:
        return None
    devices = {call.device for call in linear.src}
    if len(devices) != 1:
        if DEBUG >= 1:
            print(f"graph runner: rejected, multi-device {devices}")
        return None
    return Device[devices.pop()].graph


def compile_replay(linear: Node, bindings: list[Buffer]) -> tuple[Node, GraphRunner | None]:
    """Choose how to replay the lowered calls before assigning storage."""
    linear = lower_calls(linear)
    graph = _graph_for(linear)
    parallel_copies = {call for call in linear.src if call.body.op is Op.STORE} if graph else ()
    linear = compile_programs(plan_memory(linear, parallel_copies))
    if graph is None:
        return link_linear(linear), None

    # Arena reuse can introduce dependencies between otherwise independent calls.
    linked = link_linear(add_dependencies(linear))
    return linked, graph(linked, bindings)


def run_call(call: Node, bindings: Sequence[Buffer] = ()) -> None:
    """Run a compiled CALL with its buffer arguments resolved against the current bindings."""
    body = call.body
    if body.op is Op.STORE:
        dst, src = call_buffers(call, bindings)
        dst.copy_from(src)
    else:
        runtime = Device[call.device].runtime(body)
        runtime(call_args(call, lambda src: resolve_buffer(src, bindings)))


def run_linear(linear: Node, bindings: Sequence[Buffer] = ()) -> None:
    """Run calls in order, releasing eager-only buffers after their last use."""
    calls = deque(linear.calls)
    del linear
    for idx in range(len(calls)):
        call = calls.popleft()
        with trace(f"run_call[{idx}]", device=call.device):
            run_call(call, bindings)
