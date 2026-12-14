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


def unwrap_view(node: Node) -> tuple[Node, int, int]:
    """Return base storage, size, and element offset, validating each view."""
    node = node.base
    if node.op is Op.BUFFER_VIEW:
        base, parent_size, parent_offset = unwrap_view(node.src[0])
        size, offset = node.arg
        if node.dtype != base.dtype:
            raise ValueError(f"buffer view dtype {node.dtype} != source dtype {base.dtype}")
        assert offset >= 0 and size >= 0 and offset + size <= parent_size, "invalid buffer view range"
        return base, size, parent_offset + offset
    if node.op not in {Op.BUFFER, Op.PARAM}:
        raise TypeError(f"expected buffer binding, got {node.op}")
    return node, node.size, 0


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
        source = resolve_buffer(node.src[0], bindings)
        if node.dtype != source.dtype:
            raise ValueError(f"buffer view dtype {node.dtype} != source dtype {source.dtype}")
        return source.view(*node.arg)
    if node.op is Op.BUFFER:
        return node.buffer
    if node.op is Op.ALLOC:
        raise RuntimeError("allocation has no storage yet; plan_memory binds the allocations of a LINEAR")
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
    """Lower scheduled calls, record them for JIT replay, and bind temporary storage."""
    assert linear.op is Op.LINEAR
    if not linear.src:
        return linear
    linear = lower_calls(linear)
    for calls in capturing.values():
        calls.extend(linear.src)
    return compile_programs(linear.substitute(plan_memory(linear)))


def _compile_call(call: Node) -> Node:
    if call.body.op is Op.COPY:
        return call
    backend = Device[call.device]
    program = to_program(call.body, backend.renderer)
    with trace(f"make_kernel:{program.src[0].arg.name}", device=call.device):
        backend.make_kernel(program)
    return program.call(*call.inputs)


def compile_programs(linear: Node) -> Node:
    """Build programs for lowered calls after storage has been bound."""
    with trace("compile_programs"):
        spec.validate(linear.src, spec.scheduled_call)
        return linear.replace(src=tuple(_compile_call(call) for call in linear.src))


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
