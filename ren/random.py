from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
import hashlib
import hmac
import os

from ren.device import Device
from ren.dtype import dtypes
from ren.engine.realize import capturing
from ren.ir import Node, Op


_DERIVE_DOMAIN = b"ren/chacha20/derive/v1"
CHACHA_BLOCK_LIMIT = 1 << 32


def validate_chacha_blocks(blocks: int) -> None:
    if blocks > CHACHA_BLOCK_LIMIT:
        raise ValueError("Random operation exceeds the ChaCha20 block counter")


class ChaChaRng:
    """Allocate an independent ChaCha20 stream to each random operation."""

    seed_size = 32
    key_words = seed_size // dtypes.uint32.itemsize

    def __init__(self, device: str, seed: bytes):
        if len(seed) != self.seed_size:
            raise ValueError("Expected a 32-byte seed")

        self._seed = bytes(seed)
        self.key = Node.new_buffer(device, self.key_words, dtypes.uint32)
        self.key.buffer.copyin(memoryview(self._seed))
        self._next_stream_id = 0

    @property
    def device(self) -> str:
        return self.key.device

    def reserve(self) -> int:
        if self._next_stream_id >= 1 << 64:
            raise OverflowError("ChaCha20 stream identifiers exhausted")
        stream_id = self._next_stream_id
        self._next_stream_id += 1
        return stream_id

    def derive(self, path: str | Sequence[str]) -> ChaChaRng:
        parts = (path,) if isinstance(path, str) else tuple(path)
        if not parts:
            raise ValueError("Derivation path must not be empty")

        seed = self._seed
        for part in parts:
            if not isinstance(part, str):
                raise TypeError("Derivation path components must be strings")
            if not part:
                raise ValueError("Derivation path components must not be empty")
            try:
                encoded = part.encode("ascii")
            except UnicodeEncodeError as exc:
                raise ValueError("Derivation path components must be ASCII") from exc
            if len(encoded) >= 1 << 32:
                raise ValueError("Derivation path component is too long")
            seed = hmac.digest(seed, _DERIVE_DOMAIN + len(encoded).to_bytes(4, "little") + encoded, "sha256")

        return ChaChaRng(self.device, seed)


_seed: int | None = None
_generators: dict[str, ChaChaRng] = {}
_runtime_streams = ContextVar[tuple[Node, Iterator[int]] | None]("runtime_streams", default=None)


def seed(value: int | None = None) -> None:
    """Reset the default generators on all devices.

    For reproducible tests, pass an integer and use the devices in the same order.
    Call seed() without arguments to restore system randomness.
    """
    global _seed
    _seed = value
    _generators.clear()


def global_rng(device: str | None = None) -> ChaChaRng:
    device = Device.canonicalize(device)
    if device not in _generators:
        key = os.urandom(ChaChaRng.seed_size) if _seed is None else hashlib.sha256(f"{_seed}:{len(_generators)}".encode()).digest()
        _generators[device] = ChaChaRng(device, key)
    return _generators[device]


def rng_from_int_seed(seed: int, device: str | None = None) -> ChaChaRng:
    device = Device.canonicalize(device)
    seed_bytes = hashlib.sha256(str(seed).encode()).digest()
    return ChaChaRng(device, seed_bytes)


@contextmanager
def runtime_seed(key: Node) -> Generator[None]:
    """Use `key` for draws that don't specify a generator.

    Each draw takes the next ChaCha20 stream, starting at zero. Keep all
    draws for one key in the same scope. Reopening it repeats the streams.
    """
    if key.dtype is not dtypes.uint32 or key.size != ChaChaRng.key_words:
        raise ValueError("Expected a seed of eight uint32 words")
    with _runtime_streams.set((key, count())):
        yield


def reserve_stream(device: str | None, rng: ChaChaRng | None) -> tuple[Node, int]:
    streams = _runtime_streams.get() if rng is None else None
    # Capturing a fixed key would repeat the same draws on every replay.
    if capturing and (streams is None or streams[0].op is not Op.EXTERN):
        raise RuntimeError("Random draws during capture require a seed input via runtime_seed(). Omit the rng argument.")
    if streams is not None:
        key, ids = streams
        if device is not None and Device.canonicalize(device) != key.device:
            raise ValueError(f"Random seed is on {key.device}, got a draw on {device}")
        return key, next(ids)
    if rng is None:
        rng = global_rng(device)
    elif device is not None:
        raise TypeError("device and rng are mutually exclusive")
    return rng.key, rng.reserve()
