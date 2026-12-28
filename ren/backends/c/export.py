"""Emit a standalone C entry point for a sequence of rendered calls."""

from dataclasses import replace

from ren.device import Device
from ren.engine.codegen import render_kernel
from ren.engine.compile import prepare_linear
from ren.ir import Node, Op
from ren.renderer.cstyle import c_args, c_array


def _render(linear: Node) -> Node:
    programs = {}
    calls = []
    for call in prepare_linear(linear).src:
        if call.body.op is Op.SINK:
            body = call.body
            if body not in programs:
                info = replace(body.arg, name=f"kernel_{len(programs)}")
                programs[body] = render_kernel(body.replace(arg=info), Device.renderer_for("c"))
            call = programs[body].call(*call.inputs)
        calls.append(call)

    return Node.linear(*calls)


def export_c(name: str, linear: Node, inputs: list[Node], outputs: list[Node], seed: Node | None) -> dict[str, str]:
    slots = {slot: i for i, slot in enumerate(inputs + outputs)}
    linear = _render(linear)
    calls = linear.src
    nodes = linear.toposort()
    tables = [n for n in nodes if n.op is Op.TABLE]
    arenas = [n for n in nodes if n.op is Op.ALLOC]
    data = {node: f"data{i}" for i, node in enumerate(tables)}
    scratch = 0
    offsets = {}
    for arena in arenas:
        offsets[arena] = scratch
        scratch += arena.size

    def address(node: Node) -> str:
        base, offset = node.buffer_view
        if base.op is Op.TABLE:
            table = data[base]
            return f"{table} + {offset // base.dtype.itemsize}" if offset else table
        if base.op is Op.PARAM:
            ptr = "key" if base is seed else f"slots[{slots[base]}]"
        else:
            ptr = "scratch"
            offset += offsets[base]
        return f"(void *)((unsigned char *){ptr} + {offset})" if offset else ptr

    sources = dict.fromkeys(call.body.src[1] for call in calls if call.body.op is Op.PROGRAM)
    entry = f"ren_{name}"
    header = [
        "#pragma once",
        *(f"#define {entry}_slot{i}_bytes {n.size * n.dtype.itemsize}" for n, i in slots.items()),
        f"#define {entry}_scratch_bytes {scratch}",
    ]
    seed_arg = ""
    if seed is not None:
        header.append("// Generate a fresh secret seed with a cryptographic RNG for each run.")
        header.append(f"#define {entry}_seed_bytes {seed.size * seed.dtype.itemsize}")
        seed_arg = f", const unsigned char seed[{entry}_seed_bytes]"
    signature = f"void {entry}(void *const slots[], void *scratch{seed_arg})"
    header.append(f"{signature};")

    code = [f'#include "{name}.h"', "#include <string.h>", "#define REN_KERNEL static __attribute__((unused))"]
    code.extend(src.arg for src in sources)
    for node, table in data.items():
        assert node.dtype.fmt is not None
        values = memoryview(node.arg).cast(node.dtype.fmt)
        code.append("static const " + c_array(table, values, node.dtype.name))
    code.append(f"{signature} {{")
    if seed is not None:
        code.extend([f"  {seed.dtype.name} key[{seed.size}];", "  memcpy(key, seed, sizeof key);"])
    for call in calls:
        if call.body.op is Op.STORE:
            dst, src = call.inputs
            code.append(f"  memmove({address(dst)}, {address(src)}, {dst.size * dst.dtype.itemsize});")
        else:
            args = ", ".join(c_args(call, address))
            code.append(f"  {call.body.src[0].arg.name}({args});")
    code.append("}")
    return {f"{name}.h": "\n".join(header) + "\n", f"{name}.c": "\n".join(code) + "\n"}
