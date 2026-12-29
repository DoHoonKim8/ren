"""Generate JavaScript bindings for C functions compiled to WebAssembly."""

from importlib.resources import files

from ren.backends.c.export import export_c, scratch_size
from ren.engine.tlsf import round_up
from ren.export import Capture, c_symbol, nbytes


def export_wasm(name: str, entries: dict[str | None, Capture]) -> dict[str, str]:
    bindings = []
    for key, (linear, inputs, outputs) in entries.items():
        symbol = c_symbol(name, key)
        # Each pointer in slots[] takes four bytes on wasm32.
        slots = inputs + outputs
        offset = round_up(4 * len(slots), 16)
        layout = []
        for slot in slots:
            size = nbytes(slot)
            layout.append([offset, size])
            offset += round_up(size, 16)
        total = offset + scratch_size(linear)
        if total >= 1 << 32:
            raise ValueError(f"{symbol} needs {total} bytes of workspace, which exceeds wasm32 memory")
        bindings.append(f"    {key or name}: bind(wasm.{symbol}, {layout[: len(inputs)]}, {layout[len(inputs) :]}, {offset}, {total}),")

    sources = export_c(name, entries)
    template = files(__package__).joinpath("wasm.mjs.in").read_text(encoding="utf-8")
    sources[f"{name}.mjs"] = template.replace("$bindings", "\n".join(bindings))
    return sources
