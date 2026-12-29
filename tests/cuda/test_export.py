from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

import ren
from ren.ckks import CKKSKeySet, decode, decrypt, encode, encrypt, keygen
from ren.context import getenv
from ren.device import Device
from ren.poly import Poly
from ren.random import ChaChaRng, runtime_seed
from tests.ckks.params import small_params
from tests.utils import mixed_prime_ring


@pytest.mark.requires_cuda
def test_export_rejects_random_draw_on_another_device():
    def draw(seed):
        with runtime_seed(seed):
            return Poly.uniform(mixed_prime_ring(64), device="python")

    with pytest.raises(ValueError, match="python"):
        ren.export(draw, ChaChaRng("python", bytes(32)).key, target=Device.DEFAULT)


@pytest.mark.requires_cuda
def test_export_constant_output():
    def zero():
        return Poly.zero(mixed_prime_ring(64))

    ren.export(zero, target=Device.DEFAULT)


@pytest.mark.requires_cuda
def test_standalone_encryption_and_decryption(tmp_path):
    params = small_params()

    def encrypt_message(pt, pk, seed):
        with CKKSKeySet(params, pk=pk).context(), runtime_seed(seed):
            return encrypt(pt)

    def sample(message):
        with Device.scope("python"):
            keys = keygen(params)
            assert keys.sk is not None and keys.pk is not None
            with keys.context():
                return encode([message], msg_bound=10, level=2).realize(), keys.pk.realize(), keys.sk.realize()

    pt, pk, sk = sample(1)
    key = ChaChaRng("python", bytes(32)).key
    ct = encrypt_message(pt, pk, key).realize()
    device = Device.DEFAULT
    files = ren.export(
        {"encrypt": (encrypt_message, (pt, pk, key)), "decrypt": (lambda ct, sk: decrypt(ct, secret=sk), (ct, sk))},
        target=device,
        name="ops",
    )
    files.update(ren.export(decrypt, ct, secret=sk, target=device))
    for name, source in files.items():
        (tmp_path / name).write_text(source)
    (tmp_path / "caller.c").write_text("""
#include "ops.h"
#include "decrypt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char a[ren_ops_encrypt_output_0_bytes];

static void *next(void *dst, size_t slot, size_t bytes) {
  if (!dst) return slot ? NULL : a;
  // Save the first ciphertext component before reusing its buffer for the second.
  if (slot) memcpy(a, dst, sizeof a);
  return dst;
}

int main(int argc, char **argv) {
  ren_ops *ops;
  ren_decrypt *dec;
  int device = atoi(argv[1]);
  if (ren_ops_create(device, &ops) || ren_decrypt_create(device, &dec)) return 1;
  static unsigned char m[ren_ops_encrypt_input_0_bytes], pk_a[ren_ops_encrypt_input_1_bytes], pk_b[ren_ops_encrypt_input_2_bytes];
  unsigned char b[ren_ops_encrypt_output_1_bytes], sk[ren_ops_decrypt_input_2_bytes], out[ren_ops_decrypt_output_0_bytes];
  static unsigned char seed[ren_ops_encrypt_input_3_bytes];
  const void *inputs[] = {m, pk_a, pk_b, seed};
  if (ren_ops_encrypt(ops, inputs, next, NULL) != -1) return 3;
  while (fread(m, sizeof m, 1, stdin)) {
    if (!fread(pk_a, sizeof pk_a, 1, stdin) || !fread(pk_b, sizeof pk_b, 1, stdin) || !fread(sk, sizeof sk, 1, stdin)) return 2;
    if (!fread(seed, sizeof seed, 1, stdin)) return 2;
    if (ren_ops_encrypt(ops, inputs, next, b)) return 4;
    const void *args[] = {a, b, sk};
    unsigned char check[ren_decrypt_output_0_bytes];
    if (ren_ops_decrypt(ops, args, next, out) || ren_decrypt_run(dec, args, next, check) || memcmp(out, check, sizeof out)) return 5;
    fwrite(a, sizeof a, 1, stdout);
    fwrite(b, sizeof b, 1, stdout);
    fwrite(out, sizeof out, 1, stdout);
  }
  ren_decrypt_destroy(dec);
  ren_ops_destroy(ops);
  return 0;
}
""")
    nvcc = shutil.which("nvcc")
    assert nvcc is not None
    include = Path(nvcc).resolve().parents[1] / "include"
    cc = shlex.split(getenv("CC", "cc"))
    subprocess.run([*cc, "-std=c11", f"-I{include}", "caller.c", "ops.c", "decrypt.c", "-lcuda", "-o", "caller"], cwd=tmp_path, check=True)

    # Reuse both handles across keys and vary the seed for the same message and public key.
    first, second = sample(2), sample(3)
    data, expected = bytearray(), bytearray()
    for i, ((pt, pk, sk), message) in enumerate(((first, 2), (first, 2), (second, 3)), start=1):
        for p in ren.PolyContainer.polys(pt, pk, sk):
            data.extend(p.tobytes())
        seed = bytes([i]) * ChaChaRng.seed_size
        data.extend(seed)
        ct = encrypt_message(pt, pk, ChaChaRng("python", seed).key).realize()
        with CKKSKeySet(params, sk=sk).context():
            recovered = decrypt(ct)
            assert decode(recovered, 1)[0] == pytest.approx(message)
        for p in (ct.a, ct.b, recovered.m):
            expected.extend(p.tobytes())

    result = subprocess.run(["./caller", device.split(":")[1]], cwd=tmp_path, input=data, stdout=subprocess.PIPE, check=True)
    assert result.stdout == expected
