from ren.device import Device
from ren.engine.codegen import lower_calls, to_program
from ren.engine.memory import plan_memory
from ren.ir import Node, Op, spec
from ren.prof import trace


def prepare_linear(linear: Node) -> Node:
    """Lower scheduled calls and plan temporary storage without binding externals."""
    assert linear.op is Op.LINEAR
    return plan_memory(lower_calls(linear))


def compile_linear(linear: Node) -> Node:
    return compile_programs(prepare_linear(linear))


def _compile_call(call: Node) -> Node:
    if call.body.op is Op.STORE:
        return call
    return to_program(call.body, Device.renderer_for(call.device)).call(*call.inputs)


def compile_programs(linear: Node) -> Node:
    """Build programs for lowered calls after storage has been planned."""
    with trace("compile_programs"):
        spec.validate(linear.src, spec.scheduled_call)
        return linear.replace(src=tuple(_compile_call(call) for call in linear.src))
