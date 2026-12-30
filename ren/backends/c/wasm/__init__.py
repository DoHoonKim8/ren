"""Generate JavaScript bindings for C functions compiled to WebAssembly."""

from importlib.resources import files

from ren.backends.c.export import export_c, scratch_size
from ren.engine.tlsf import round_up
from ren.export import Capture, c_symbol, nbytes


def wasm_module(name: str, sources: dict[str, str], symbols: list[str], bindings: str) -> dict[str, str]:
    runtime = files(__package__).joinpath("runtime.js").read_text(encoding="utf-8")
    c_files = " ".join(filename for filename in sources if filename.endswith(".c"))
    flags = f"""{c_files}
-O3 --no-entry -sMODULARIZE -sEXPORT_NAME=initRen -sFILESYSTEM=0
-sALLOW_MEMORY_GROWTH -sINITIAL_HEAP=0 -sMAXIMUM_MEMORY=4GB
-sINCOMING_MODULE_JS_API=wasmBinary -sEXPORTED_RUNTIME_METHODS=HEAPU8
-sEXPORTED_FUNCTIONS=_memalign,_free,{",".join(f"_{symbol}" for symbol in symbols)}
--extern-post-js {name}.bindings.js -o {name}.mjs
"""
    return {**sources, f"{name}.bindings.js": runtime + "\n" + bindings, f"{name}.rsp": flags}


def export_wasm(name: str, entries: dict[str | None, Capture]) -> dict[str, str]:
    symbols, bindings = [], []
    for key, (linear, inputs, outputs) in entries.items():
        symbol = c_symbol(name, key)
        ins = [nbytes(slot) for slot in inputs]
        outs = [nbytes(slot) for slot in outputs]
        scratch = scratch_size(linear)
        # Each pointer in slots[] takes four bytes on wasm32.
        total = sum(round_up(n, 16) for n in (4 * (len(ins) + len(outs)), scratch, *ins, *outs))
        if total >= 1 << 32:
            raise ValueError(f"{symbol} needs {total} bytes of workspace, which exceeds wasm32 memory")
        symbols.append(symbol)
        bindings.append(f"    {key or name}: bind(m._{symbol}, {ins}, {outs}, {scratch}),")

    template = files(__package__).joinpath("bindings.js.in").read_text(encoding="utf-8")
    return wasm_module(name, export_c(name, entries), symbols, template.replace("$functions", "\n".join(bindings)))
