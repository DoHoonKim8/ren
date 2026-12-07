from collections import deque
from collections.abc import Sequence

from ren.buffer import Buffer
from ren.device import Device
from ren.ir import Op
from ren.ir.node import Node
from ren.kernel import KernelInfo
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
    """Resolve a CALL's positional buffer arguments."""
    return [src.buffer if src.op is Op.BUFFER else resolve_buffer(src, bindings) for src in call.inputs]


def call_op(call: Node) -> Op:
    """Return the operation computed by a CALL body."""
    body = call.src[0]
    if body.op is Op.SINK and body.src and body.src[0].op is Op.STORE:
        return body.src[0].src[1].op
    return body.op


# Scheduled calls collected by the active JIT capture.
capturing: dict[object, list[Node]] = {}


def compile_linear(linear: Node) -> Node:
    """Compile a scheduled LINEAR before executing its calls."""
    assert linear.op is Op.LINEAR
    for call in linear.src:
        body = call.src[0]
        if body.op is not Op.COPY:
            assert body.op is Op.SINK and isinstance(body.arg, KernelInfo)
            with trace(f"make_kernel:kernel_{call_op(call).name.lower()}", device=body.arg.device):
                Device[body.arg.device].make_kernel(body)
    return linear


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
    bufs = [buf.ensure_allocated() for buf in call_buffers(call, bindings)]
    body = call.src[0]
    if body.op is Op.COPY:
        _copy(*bufs)
    else:
        Device[call.device].make_kernel(body)(bufs)


def run_linear(linear: Node, bindings: Sequence[Buffer] = ()) -> None:
    """Run calls in order, releasing eager-only buffers after their last use."""
    calls = deque(linear.src)
    del linear
    for idx in range(len(calls)):
        call = calls.popleft()
        with trace(f"run_call[{idx}]", device=call.device):
            run_call(call, bindings)
