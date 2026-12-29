"""Emit standalone C functions with shared kernels and tables."""

from dataclasses import replace

from ren.device import Device
from ren.engine.codegen import render_kernel
from ren.export import Capture, nbytes
from ren.ir import Node, Op
from ren.renderer.cstyle import c_args, c_array


def scratch_size(linear: Node) -> int:
    # Sequential calls on one device share a single arena, if they need one.
    return next((nbytes(n) for n in linear.toposort() if n.op is Op.ALLOC), 0)


def export_c(name: str, entries: dict[str, Capture]) -> dict[str, str]:
    renderer = Device.renderer_for("c")
    programs: dict[Node, Node] = {}
    data: dict[Node, str] = {}
    header, functions = ["#pragma once"], []

    for prefix, (linear, inputs, outputs, seed) in entries.items():
        slots = {slot: i for i, slot in enumerate(inputs + outputs)}

        def address(node: Node) -> str:
            base, offset = node.buffer_view
            if base.op is Op.TABLE:
                table = data.setdefault(base, f"data{len(data)}")
                return f"{table} + {offset // base.dtype.itemsize}" if offset else table
            if base.op is Op.PARAM:
                ptr = "key" if base is seed else f"slots[{slots[base]}]"
            else:
                ptr = "scratch"
            return f"(void *)((unsigned char *){ptr} + {offset})" if offset else ptr

        header.extend(f"#define {prefix}_slot{i}_bytes {nbytes(n)}" for n, i in slots.items())
        header.append(f"#define {prefix}_scratch_bytes {scratch_size(linear)}")
        seed_arg = ""
        if seed is not None:
            header.append("// Generate a fresh secret seed with a cryptographic RNG for each run.")
            header.append(f"#define {prefix}_seed_bytes {nbytes(seed)}")
            seed_arg = f", const unsigned char seed[{prefix}_seed_bytes]"
        signature = f"void {prefix}(void *const slots[], void *scratch{seed_arg})"
        header.append(f"{signature};")

        functions.append(f"{signature} {{")
        if seed is not None:
            functions.extend([f"  {seed.dtype.name} key[{seed.size}];", "  memcpy(key, seed, sizeof key);"])
        for call in linear.src:
            if call.body.op is Op.STORE:
                dst, src = call.inputs
                functions.append(f"  memmove({address(dst)}, {address(src)}, {nbytes(dst)});")
                continue
            if call.body not in programs:
                body = call.body
                if body.op is Op.SINK:
                    body = body.replace(arg=replace(body.arg, name=f"kernel_{len(programs)}"))
                programs[call.body] = render_kernel(body, renderer)
            program = programs[call.body]
            args = ", ".join(c_args(program.call(*call.inputs), address))
            functions.append(f"  {program.src[0].arg.name}({args});")
        functions.append("}")

    code = [f'#include "{name}.h"', "#include <string.h>", "#define REN_KERNEL static __attribute__((unused))"]
    code.extend(dict.fromkeys(program.src[1].arg for program in programs.values()))
    for node, table in data.items():
        assert node.dtype.fmt is not None
        values = memoryview(node.arg).cast(node.dtype.fmt)
        code.append("static const " + c_array(table, values, node.dtype.name))
    return {f"{name}.h": "\n".join(header) + "\n", f"{name}.c": "\n".join(code + functions) + "\n"}
