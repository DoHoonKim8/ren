from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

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
        spec = source.spec
        if node.dtype != spec.dtype or node.arg.size != spec.size or node.arg.device != spec.device:
            raise ValueError(f"execution buffer {node.arg.slot} does not match its parameter")
        return source
    if node.op in {Op.AS_RING, Op.AFTER}:
        return resolve_buffer(node.src[0], bindings)
    if node.op is Op.BUFFER_VIEW:
        if node.storage_base.op is Op.BUFFER:
            return node.buffer
        return resolve_buffer(node.src[0], bindings).view(*node.arg, node.dtype)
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


# Scheduled calls collected by the active JIT capture.
capturing: dict[object, list[Node]] = {}


def compile_linear(linear: Node) -> Node:
    """Lower scheduled calls, record them for JIT replay, and plan temporary storage."""
    assert linear.op is Op.LINEAR
    if not linear.src:
        return linear
    linear = lower_calls(linear)
    for calls in capturing.values():
        calls.extend(linear.src)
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


def link_linear(linear: Node) -> Node:
    """Give each arena its own buffer for this execution plan."""
    return linear.map(lambda n: bind_alloc(n) if n.op is Op.ALLOC else None)


def _copy(dst: Buffer, src: Buffer) -> None:
    """Copy a buffer to another device."""
    # Use transfer if: allocator supports it AND same device type
    if dst._allocator.supports_transfer and dst.device.split(":")[0] == src.device.split(":")[0]:
        dst._allocator.transfer(dst._buf, src._buf, dst.nbytes, Device[src.device], Device[dst.device])
    else:
        # Host-mediated fallback
        host = memoryview(bytearray(src.nbytes))
        src.copyout(host)
        dst.copyin(host)


def run_call(call: Node, bindings: Sequence[Buffer] = ()) -> None:
    """Run a compiled CALL with its buffer arguments resolved against the current bindings."""
    body = call.body
    if body.op is Op.COPY:
        _copy(*copy_buffers(call, bindings))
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
