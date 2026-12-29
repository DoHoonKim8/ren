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


def c_symbol(name: str, key: str | None = None) -> str:
    return f"ren_{name}" if key is None else f"ren_{name}_{key}"


def _check_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("provide an export name starting with a letter and containing only letters, digits and underscores")
    return name


def _export_target(target: str) -> tuple[str, Callable[[str, dict[str | None, Capture]], dict[str, str]]]:
    match target.strip().lower():
        case "c":
            from ren.backends.c.export import export_c

            return "c", export_c
        case "wasm":
            from ren.backends.c.wasm import export_wasm

            return "c", export_wasm
        case _ if Device.is_cuda(target):
            from ren.backends.cuda.export import export_cuda

            return Device.canonicalize(target), export_cuda
    raise ValueError(f"unsupported export target: {target}")


def export(fn: Callable | Mapping[str, tuple[Callable, tuple]], /, *args, target: str = "c", name: str | None = None, **kwargs) -> dict[str, str]:
    """Generate a standalone C source file and header for one or more functions.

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

    With `target="wasm"`, Ren also generates JavaScript bindings. To compile
    `ops.c` to WebAssembly with Emscripten, run

        emcc ops.c -O3 --no-entry -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sINITIAL_HEAP=0 -fvisibility=default -Wl,--export-dynamic -o ops.wasm

    Import `load` from `ops.mjs` and pass it the bytes of `ops.wasm`.
    `const ops = await load(bytes)` gives you `ops.square` and `ops.add`.
    A single function uses its export name. Pass one `Uint8Array` per input.
    Each call returns an array of `Uint8Array` copies, one per distinct
    output in return order. Each instance keeps enough memory for its
    largest call and reuses the workspace without clearing it between calls.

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
    device, generate = _export_target(target)

    entries: dict[str | None, Capture]
    if isinstance(fn, Mapping):
        if not fn or args or kwargs:
            raise TypeError("pass a nonempty mapping with example arguments for each function")
        entries = {_check_name(key): _capture(device, f, inputs, {}) for key, (f, inputs) in fn.items()}
    else:
        entries = {None: _capture(device, fn, args, kwargs)}
    linears = lower_functions([linear for linear, *_ in entries.values()])
    for key, linear in zip(entries, linears, strict=True):
        _, inputs, outputs = entries[key]
        entries[key] = plan_memory(linear), inputs, outputs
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
