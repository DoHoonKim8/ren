import shutil
import subprocess

import pytest

from ren import export
from ren.poly import Poly
from ren.random import ChaChaRng, runtime_seed
from tests.utils import mixed_prime_ring


@pytest.mark.skipif(not shutil.which("emcc") or not shutil.which("node"), reason="requires Emscripten and Node.js")
def test_wasm(tmp_path):
    ring = mixed_prime_ring(256)

    def sample(seed):
        with runtime_seed(seed):
            return Poly.uniform(ring).ntt()

    def combine(x, y):
        return (x * y).intt(), (x - y).intt()

    seeds = bytes(range(64))
    a, b = (ChaChaRng("python", seed).key for seed in (seeds[:32], seeds[32:]))
    x, y = sample(a).realize(), sample(b).realize()
    files = export({"sample": (sample, (a,)), "combine": (combine, (x, y))}, name="ops", target="wasm")
    for filename, content in files.items():
        (tmp_path / filename).write_text(content)
    subprocess.run(["emcc", "@ops.rsp"], cwd=tmp_path, check=True)
    (tmp_path / "test.mjs").write_text("""
import assert from "node:assert/strict";
import {readFileSync, renameSync} from "node:fs";
import {load} from "./ops.mjs";

const seeds = readFileSync(0);
const local = await load();
const [x] = local.sample(seeds.subarray(0, 32));

// The second load must use the supplied bytes even when ops.wasm is gone.
renameSync("ops.wasm", "other.wasm");
const ops = await load(readFileSync("other.wasm"));
assert.throws(() => ops.sample(), TypeError);
assert.throws(() => ops.sample(seeds), TypeError);
const [y] = ops.sample(seeds.subarray(32));
const outputs = ops.combine(x, y);
assert.throws(() => ops.combine(x, y.subarray(1)), TypeError);
ops.combine(y, x);
for (const data of [x, y, ...outputs]) process.stdout.write(data);
""")
    result = subprocess.run(["node", "test.mjs"], cwd=tmp_path, input=seeds, stdout=subprocess.PIPE, check=True)
    assert result.stdout == b"".join(p.tobytes() for p in (x, y, *combine(x, y)))
