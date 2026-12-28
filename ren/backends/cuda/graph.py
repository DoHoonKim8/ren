import ctypes
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ren.buffer import Buffer
from ren.context import DEBUG
from ren.device import Device
from ren.engine.realize import call_args, resolve_buffer
from ren.ir import Node, Op
from ren.ir.call import buffer_bindings, program_bindings

from . import api as cuda

if TYPE_CHECKING:
    from .backend import CUDABackend


def _safe_destroy(handle: Any, destroy_fn: Any) -> None:
    if handle is not None:
        try:
            destroy_fn(handle)
        except Exception:
            pass


@dataclass(slots=True)
class _GraphNode:
    handle: Any
    params: Any
    bindings: list[tuple[ctypes.c_void_p, int, int]]  # address field, slot, byte offset
    # kernelParams points to argv, which stores the address of each value in args.
    args: list[Any] | None
    argv: Any

    def bind(self, addresses: dict[int, int]) -> bool:
        changed = False
        for target, slot, offset in self.bindings:
            address = addresses[slot] + offset
            if target.value != address:
                target.value = address
                changed = True
        return changed


class CUDAGraphRunner:
    """Replay a CUDA graph with updated kernel and copy arguments."""

    def __init__(self, linear: Node, bindings: list[Buffer]):
        device = linear.src[0].device
        assert Device.is_cuda(device)
        self.backend = Device[device]
        self._dynamic_nodes: list[_GraphNode] = []
        self._uploads: list[tuple[memoryview, int, slice]] = []
        self._params: dict[int, Node] = {}
        self._copy_events: dict[CUDABackend, int] = {}
        self._staging_bufs: list[int] = []
        self._staging_event: int | None = None
        self._graph: Any | None = None
        self._graph_exec: Any | None = None
        self._closed: bool = False

        try:
            self._build_graph(linear, bindings)
        except Exception:
            self.close()
            raise
        self.backend._graphs.add(self)

    def _build_graph(self, linear: Node, slots: list[Buffer]) -> None:
        inputs = dict.fromkeys(src for call in linear.calls for _, src in buffer_bindings(call))
        buffers = {src: resolve_buffer(src, slots).ensure_allocated() for src in inputs}
        dynamic = {}
        for src in inputs:
            base, offset = src.buffer_view
            if base.op is Op.PARAM:
                self._params[base.arg.slot] = base
                dynamic[src] = base.arg.slot, offset

        # Allocating peer buffers can change the current context.
        cuda.ctx_set_current(self.backend.context)
        self._graph = cuda.graph_create()
        # Kernels with fixed arguments can reuse scratch because CUDA copies the arguments when we add each node.
        scratch = cuda.make_kernel_node_params()
        nodes: dict[Node, Any] = {}
        peer_copies: dict[CUDABackend, list[Any]] = {}
        for step in linear.src:
            call = step.base
            peer = None
            args = argv = None
            if call.body.op is Op.STORE:
                dst, src = call.inputs
                dst_ptr, size = buffers[dst]._buf, buffers[dst].nbytes
                if Device.is_cuda(src.device):
                    peer = Device[src.device]
                    params = cuda.make_memcpy_dtod_params(peer.context, dst_ptr, buffers[src]._buf, size)
                    operands = call.inputs
                else:
                    staging = cuda.mem_host_alloc(size)
                    self._staging_bufs.append(staging)
                    view = ctypes.memoryview_at(staging, size)
                    if src in dynamic:
                        slot, offset = dynamic[src]
                        self._uploads.append((view, slot, slice(offset, offset + size)))
                    else:
                        buffers[src].copyout(view)
                    params = cuda.make_memcpy_htod_params(self.backend.context, dst_ptr, staging, size)
                    operands = (dst,)
                bindings = [(cuda.memcpy_node_arg(params, i), *dynamic[buf]) for i, buf in enumerate(operands) if buf in dynamic]
            else:
                program = self.backend.runtime(call.body)
                args = program.args(call_args(call, buffers.__getitem__))
                bindings = [(args[i], *dynamic[src]) for i, (_, src) in enumerate(program_bindings(call)) if src in dynamic]
                params = cuda.make_kernel_node_params() if bindings else scratch
                argv = cuda.set_kernel_node_params(params, program.func, program.grid, program.block, args, program.shared_mem)

            dependencies = [nodes[d] for d in step.src[1:]] if step.op is Op.AFTER else []
            nodes[step] = node = cuda.graph_add_node(self._graph, dependencies, params)
            if peer is not None and peer is not self.backend:
                peer_copies.setdefault(peer, []).append(node)
            if bindings:
                self._dynamic_nodes.append(_GraphNode(node, params, bindings, args, argv))

        # Allow source reuse as soon as all its copies finish.
        for peer, copies in peer_copies.items():
            event = self._copy_events[peer] = cuda.event_create()
            cuda.graph_add_node(self._graph, copies, cuda.make_event_record_node_params(event))
        self._graph_exec = cuda.graph_instantiate(self._graph, self.backend.stream)
        if self._uploads:
            self._staging_event = cuda.event_create()
        if DEBUG >= 1:
            print(f"graph runner: instantiated {len(linear.src)} calls ({sum(c.body.op is Op.STORE for c in linear.calls)} copies)")

    def __call__(self, bindings: list[Buffer]) -> None:
        addresses = {}
        for slot, param in self._params.items():
            buf = resolve_buffer(param, bindings).ensure_allocated()
            if Device.is_cuda(buf.device):
                addresses[slot] = int(buf._buf)

        cuda.ctx_set_current(self.backend.context)
        if self._staging_event is not None:
            # The previous launch may still be reading from the staging buffers.
            cuda.event_synchronize(self._staging_event)
        for src_dev in self._copy_events:
            self.backend.wait_for(src_dev)

        for view, slot, span in self._uploads:
            view[:] = bindings[slot].as_buffer()[span]
        for node in self._dynamic_nodes:
            if node.bind(addresses):
                cuda.graph_exec_node_set_params(self._graph_exec, node.handle, node.params)

        cuda.graph_launch(self._graph_exec, self.backend.stream)
        if self._staging_event is not None:
            cuda.event_record(self._staging_event, self.backend.stream)
        if self._copy_events:
            for src_dev, event in self._copy_events.items():
                cuda.ctx_set_current(src_dev.context)
                cuda.stream_wait_event(src_dev.stream, event)
            cuda.ctx_set_current(self.backend.context)

    def close(self) -> None:
        if self._closed:
            return
        cuda.ctx_push_current(self.backend.context)
        try:
            self._closed = True
            self.backend._graphs.discard(self)
            _safe_destroy(self._graph_exec, cuda.graph_exec_destroy)
            _safe_destroy(self._graph, cuda.graph_destroy)
            self._uploads.clear()
            for ptr in self._staging_bufs:
                _safe_destroy(ptr, cuda.mem_host_free)
            for event in self._copy_events.values():
                _safe_destroy(event, cuda.event_destroy)
            _safe_destroy(self._staging_event, cuda.event_destroy)
        finally:
            cuda.ctx_pop_current()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = ["CUDAGraphRunner"]
