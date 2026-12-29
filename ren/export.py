"""Capture kernel calls without running them."""

from collections.abc import Callable, Mapping
import re

from ren import tree
from ren.container import PolyContainer
from ren.device import Device
from ren.engine.codegen import lower_functions
from ren.engine.jit import jit
from ren.engine.memory import plan_memory
from ren.ir import Node, Op, ParamArg
from ren.poly import Poly, realize


type Capture = tuple[Node, list[Node], list[Node]]


def nbytes(node: Node) -> int:
    return node.size * node.dtype.itemsize


def _check_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("provide an export name starting with a letter and containing only letters, digits and underscores")
    return name


def export(fn: Callable | Mapping[str, tuple[Callable, tuple]], /, *args, target: str = "c", name: str | None = None, **kwargs) -> dict[str, str]:
    """Generate one standalone C source file and header.

    Pass a function and example arguments, or a module name and a mapping
    of names to (function, args) pairs. For example,
    `export({"square": (square, (x,)), "add": (add, (x, y))}, name="ops")`
    generates ren_ops_square and ren_ops_add with shared kernels and tables.

    Each example Poly fixes the ring and domain of one input. The C caller
    supplies its value at runtime. For raw inputs, pass a buffer node with
    the desired dtype and element count. Other arguments are fixed at export time.

    Pass input buffers in the order returned by `tree.collect(args, kwargs, leaf=(Poly, Node))`.
    For C, put the inputs in `slots[]` followed by the outputs. Pass scratch
    as the second argument. The header gives the buffer sizes in bytes.
    Use separate buffers aligned for their element types.

    For CUDA, create one handle for the module and pass it to each function
    along with an array of host inputs. Single functions use ren_<name>_run.
    The output callback supplies writable host storage in slot order.
    It can reuse the previous buffer or return NULL to stop.

    If the function uses randomness, pass the seed as an input. For example,

        def sample(seed):
            with ren.random.runtime_seed(seed):
                return Poly.uniform(ring)

        seed = Node.new_buffer("python", 8, dtypes.uint32)
        ren.export(sample, seed)

    The caller must supply a fresh secret 32-byte seed from a cryptographic
    random generator on every call.
    """
    name = _check_name(name if name is not None else getattr(fn, "__name__", ""))
    device = Device.canonicalize(target)
    if device == "c":
        from ren.backends.c.export import export_c as generate
    elif Device.is_cuda(device):
        from ren.backends.cuda.export import export_cuda as generate
    else:
        raise ValueError(f"unsupported export target: {target}")

    if isinstance(fn, Mapping):
        if not fn or args or kwargs:
            raise TypeError("pass a nonempty mapping with example arguments for each function")
        entries = {f"ren_{name}_{_check_name(key)}": _capture(device, f, inputs, {}) for key, (f, inputs) in fn.items()}
    else:
        entries = {f"ren_{name}": _capture(device, fn, args, kwargs)}
    linears = lower_functions([linear for linear, *_ in entries.values()])
    for symbol, linear in zip(entries, linears, strict=True):
        _, inputs, outputs = entries[symbol]
        entries[symbol] = plan_memory(linear), inputs, outputs
    return generate(name, entries)


def _capture(device: str, fn: Callable, args: tuple, kwargs: dict) -> Capture:
    if not isinstance(args, tuple):
        raise TypeError("example arguments must be a tuple")

    def call(*args, **kwargs):
        outputs = PolyContainer.polys(fn(*args, **kwargs))
        # Keep the compute device even when simplification folds an output to a constant.
        return outputs if device == "c" else [Poly(p.node.bufferize(device).copy_to_device("python")) for p in outputs]

    inputs, spec = tree.extract((args, kwargs), leaf=(Poly, Node))
    realize(*(p for p in inputs if isinstance(p, Poly)))
    args_in = []
    examples = []
    for i, p in enumerate(inputs):
        dtype, size = (p.ring.dtype, p.ring.storage_size) if isinstance(p, Poly) else (p.dtype, p.size)
        slot = Node(Op.EXTERN, dtype, arg=ParamArg(i, size, device))
        args_in.append(Node.param(i, slot))
        examples.append(Poly(slot.as_ring(p.ring, p.domain)) if isinstance(p, Poly) else slot)
    with Device.scope(device):
        args, kwargs = spec.unflatten(examples)
        linear, ret, params = jit(call).capture(args, kwargs, len(inputs))

    if any(p.node.base not in params for p in ret) or any(n.op is Op.BUFFER for n in linear.toposort()):
        raise ValueError("pass captured buffers as explicit export arguments")

    outputs = list(params.values())
    copies = [step for step in linear.src if step.device != device]
    if any(step.body.op is not Op.STORE or step.inputs[1].device != device for step in copies):
        raise ValueError("export requires all calls to run on the target device")
    if [step.inputs[0] for step in copies] != ([] if device == "c" else outputs):
        raise ValueError("export requires host copies in output order")

    return linear, args_in, outputs
