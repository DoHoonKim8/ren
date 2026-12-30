export async function load(bytes) {
  const m = await initRen({wasmBinary: bytes});
  return bindings(m);
}

function withBuffers(m, sizes, run) {
  let total = 0;
  const offsets = sizes.map(size => {
    const offset = total;
    total += Math.ceil(size / 16) * 16;
    return offset;
  });
  const base = m._memalign(16, total);
  if (!base) throw new RangeError("out of Wasm memory");
  try {
    return run(...offsets.map(offset => base + offset));
  } finally {
    m._free(base);
  }
}
