import re

from ren.dtype import dtypes
from ren.ir import Node, Op
from ren.ir.call import program_bindings


_SCALAR_TYPES = {dtypes.int32: "int", dtypes.uint64: "unsigned long long"}


def _signature(source: str, name: str) -> list[str]:
    """Read the parameter declarations for a CUDA kernel from its source."""
    match = re.search(rf"__global__\s+void\s+{re.escape(name)}\s*\(([^)]*)\)", source)
    assert match is not None, f"{name} is not a kernel entry point"
    return [" ".join(param.split()) for param in match.group(1).split(",")]


def assert_matches_signature(call: Node) -> None:
    assert call.op is Op.CALL and call.body.op is Op.PROGRAM
    sink, source = call.body.src
    outs = call.body.arg.outs
    outputs = {call.inputs[slot] for slot in outs}
    assert sink.op is Op.SINK and source.op is Op.SOURCE

    declared = _signature(source.arg, sink.arg.name.split("<", 1)[0])
    for (param, binding), declaration in zip(program_bindings(call), declared, strict=True):
        assert param is Node.param(param.arg.slot, binding)
        if not param.is_scalar_param:
            assert "*" in declaration, f"{declaration!r} is not a buffer"
            if binding in outputs and call.inputs.count(binding) > 1:
                assert "__restrict__" not in declaration, f"{declaration!r} aliases an output"
            # CUDA dependency tracking relies on outs listing every writable buffer.
            assert (param.arg.slot in outs) == ("const" not in declaration), f"{declaration!r} disagrees with {outs=}"
        else:
            assert "*" not in declaration and declaration.startswith(_SCALAR_TYPES[param.dtype] + " "), f"{declaration!r} is not {param.dtype.name}"
