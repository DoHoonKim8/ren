"""Emit CUDA driver API launchers with shared device tables and compiled kernels."""

import json
from pathlib import Path
from string import Template

from ren.engine.compile import compile_programs
from ren.engine.tlsf import round_up
from ren.export import Capture, nbytes
from ren.ir import Node, Op
from ren.renderer.cstyle import c_args


def export_cuda(name: str, entries: dict[str, Capture]) -> dict[str, str]:
    handle = f"ren_{name}"
    header = [
        f"""#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {{
#endif
typedef struct {handle} {handle};
int {handle}_create(int device, {handle} **result);
void {handle}_destroy({handle} *s);
// Each call runs synchronously and returns zero on success.
// next(ctx, slot, bytes) returns a writable host buffer or NULL to stop the run with -1.
// Slots arrive in order starting at zero. The previous copy is complete when next is called again."""
    ]
    tables: dict[Node, str] = {}
    modules: dict[Node, int] = {}
    blocks: dict[tuple[Node, int], str] = {}
    data, init, functions = [], [], []

    def embed(blob: bytes) -> str:
        var = f"data_{len(data)}"
        lines = (blob[i : i + 32] for i in range(0, len(blob), 32))
        literal = "\n".join('"' + "\\x" + line.hex(" ").replace(" ", "\\x") + '"' for line in lines)
        data.append(f"static const unsigned char {var}[] =\n{literal};")
        return var

    def launch(body: Node, args: str) -> str:
        info, binary = body.arg, body.src[-1]
        if binary not in modules:
            i = modules[binary] = len(modules)
            cubin, symbol = binary.arg
            init.append(f"cuModuleLoadData(&s->modules[{i}], {embed(cubin)})")
            init.append(f"cuModuleGetFunction(&s->functions[{i}], s->modules[{i}], {json.dumps(symbol.decode())})")
        fn = f"s->functions[{modules[binary]}]"
        if info.threads:
            key = binary, info.shared_mem
            if key not in blocks:
                block = blocks[key] = f"s->blocks[{len(blocks)}]"
                init.append(f"cuOccupancyMaxPotentialBlockSize(&(int){{0}}, &{block}, {fn}, NULL, {info.shared_mem}, 0)")
            block = blocks[key]
            dims = f"({info.threads}ULL + {block} - 1) / {block}, 1, 1, {block}, 1, 1"
        else:
            grid, block_size = (size + (1,) * (3 - len(size)) for size in (info.global_size, info.local_size))
            dims = ", ".join(map(str, (*grid, *block_size)))
        return f"cuLaunchKernel({fn}, {dims}, {info.shared_mem}, NULL, (void*[]){{{args}}}, NULL)"

    for prefix, (linear, inputs, outputs, seed) in entries.items():
        if prefix in {f"{handle}_create", f"{handle}_destroy"}:
            raise ValueError(f"{prefix} is reserved for the CUDA handle")
        for kind, nodes in (("input", inputs), ("output", outputs)):
            header.extend(f"#define {prefix}_{kind}_{i}_bytes {nbytes(node)}" for i, node in enumerate(nodes))
        seed_arg = ""
        if seed is not None:
            header.append("// Generate a fresh secret seed with a cryptographic RNG for each run.")
            header.append(f"#define {prefix}_seed_bytes {nbytes(seed)}")
            seed_arg = f", const unsigned char seed[{prefix}_seed_bytes]"
        function = f"{handle}_run" if prefix == handle else prefix
        signature = f"int {function}({handle} *s, const void *const inputs[]{seed_arg}, void *(*next)(void *, size_t slot, size_t bytes), void *ctx)"
        header.append(signature + ";")

        linear = compile_programs(linear)
        slots = {dst: i for i, dst in enumerate(outputs)}
        offsets, scratch = {}, 0
        for node in linear.toposort():
            if node.op is Op.TABLE and node not in tables:
                ptr = tables[node] = f"s->tables[{len(tables)}]"
                init.append(f"cuMemAlloc(&{ptr}, {nbytes(node)})")
                init.append(f"cuMemcpyHtoD({ptr}, {embed(node.arg)}, {nbytes(node)})")
            elif node.op in {Op.PARAM, Op.ALLOC} and node not in slots:
                offsets[node] = scratch
                scratch += round_up(nbytes(node), 256)

        def address(node: Node) -> str:
            base, offset = node.buffer_view
            if base.op is Op.TABLE:
                return tables[base] + (f" + {offset}" if offset else "")
            return f"scratch + {offsets[base] + offset}"

        run = [f"cuMemAlloc(&scratch, {scratch})"] if scratch else []
        if seed is not None:
            run.append(f"cuMemcpyHtoD({address(seed)}, seed, {nbytes(seed)})")
        for i, slot in enumerate(inputs):
            if slot in offsets:
                run.append(f"cuMemcpyHtoD({address(slot)}, inputs[{i}], {nbytes(slot)})")
        for call in linear.src:
            if call.body.op is Op.STORE:
                dst, src = call.inputs
                if dst in slots:
                    run.append(f"read_output(next, ctx, {slots[dst]}, {address(src)}, {nbytes(dst)})")
                else:
                    run.append(f"cuMemcpyDtoD({address(dst)}, {address(src)}, {nbytes(dst)})")
            else:
                args = c_args(call, lambda n: f"(CUdeviceptr){{{address(n)}}}")
                run.append(launch(call.body, ", ".join(f"&{value}" for value in args)))

        functions.append(f"""{signature} {{
  int status = cuCtxPushCurrent(s->ctx);
  if (status != CUDA_SUCCESS) return status;
  CUdeviceptr scratch = 0;
{"\n".join(f"  CHECK({op});" for op in run)}
done:
  if (scratch) cuMemFree(scratch);
  cuCtxPopCurrent(&(CUcontext){{0}});
  return status;
}}
""")

    header.extend(["#ifdef __cplusplus", "}", "#endif"])
    source = Template(Path(__file__).with_name("export.c.in").read_text()).substitute(
        name=name,
        prefix=handle,
        data="\n".join(data),
        tables=max(1, len(tables)),
        modules=max(1, len(modules)),
        blocks=max(1, len(blocks)),
        init="\n".join(f"  CHECK({op});" for op in init),
        functions="\n".join(functions),
    )
    return {f"{name}.h": "\n".join(header) + "\n", f"{name}.c": source}
