from collections import deque
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from ren.buffer import Buffer
from ren.device import Device
from ren.engine.codegen import lower_calls, to_program
from ren.engine.memory import plan_memory
from ren.ir import Op, spec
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


def copy_buffers(call: Node, bindings: Sequence[Buffer]) -> tuple[Buffer, Buffer]:
    dst, src = call_buffers(call, bindings)
    return dst.ensure_allocated(), src.ensure_allocated()


def resolve_scalar(node: Node) -> int:
    if node.op in {Op.CONST, Op.CAST} and (value := node.const_val) is not None:
        return value
    raise TypeError(f"expected a scalar constant, got {node.op}")


class _Capture(Protocol):
    def add_export(self, body: Node, bindings: tuple[Node, ...]) -> None: ...


capturing: list[_Capture] = []


def compile_linear(linear: Node) -> Node:
    """Lower scheduled calls and plan temporary storage without binding externals."""
    assert linear.op is Op.LINEAR
    return compile_lowered(lower_calls(linear))


def compile_lowered(linear: Node) -> Node:
    return compile_programs(plan_memory(linear))


def _compile_call(call: Node) -> Node:
    if call.body.op is Op.COPY:
        return call
    backend = Device[call.device]
    program = to_program(call.body, backend.renderer)
    with trace(f"make_kernel:{program.src[0].arg.name}", device=call.device):
        backend.make_kernel(program)
    return program.call(*call.inputs)


def compile_programs(linear: Node) -> Node:
    """Build programs for lowered calls after storage has been planned."""
    with trace("compile_programs"):
        spec.validate(linear.src, spec.scheduled_call)
        return linear.replace(src=tuple(_compile_call(call) for call in linear.src))


def bind_alloc(alloc: Node) -> Node:
    """Give this allocation its own buffer."""
    return Node.new_buffer(alloc.device, alloc.size, alloc.dtype)


def bind_extern(node: Node, bindings: Sequence[Node]) -> Node | None:
    if node.op is not Op.EXTERN:
        return None
    i = node.arg.slot
    if not 0 <= i < len(bindings) or bindings[i].storage_base.op is not Op.BUFFER or bindings[i].as_extern(i) is not node:
        raise ValueError(f"missing or incompatible buffer for external slot {i}")
    return bindings[i]


def link_linear(linear: Node, bindings: Sequence[Node] = ()) -> Node:
    """Bind external storage and give each arena its own buffer."""
    return linear.map(lambda n: bind_alloc(n) if n.op is Op.ALLOC else bind_extern(n, bindings))


def run_call(call: Node, bindings: Sequence[Buffer] = ()) -> None:
    """Run a compiled CALL with its buffer arguments resolved against the current bindings."""
    body = call.body
    if body.op is Op.COPY:
        dst, src = call_buffers(call, bindings)
        dst.copy_from(src)
    else:
        kernel = Device[call.device].make_kernel(body)
        kernel(call_args(call, lambda src: resolve_buffer(src, bindings)))


def run_linear(linear: Node, bindings: Sequence[Buffer] = ()) -> None:
    """Run calls in order, releasing eager-only buffers after their last use."""
    calls = deque(linear.src)
    del linear
    for idx in range(len(calls)):
        call = calls.popleft()
        with trace(f"run_call[{idx}]", device=call.device):
            run_call(call, bindings)
