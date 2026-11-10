"""`cosmiq.checkpoint/1` (contracts R1): a checkpoint is a JSON header and one raw blob, under
one sha256, and never pickle.

The layout, little-endian:

| Offset | Size | Content |
| --- | --- | --- |
| 0 | 8 | `b"COSMIQCK"` |
| 8 | 2 | version, u16, = 1 |
| 10 | 2 | reserved, = 0 |
| 12 | 8 | H, the header's length, u64 |
| 20 | H | the header: compact ASCII JSON, keys in `HEADER_KEYS`' order |
| 20 + H | p | zeros, to a multiple of 64 |
| 20 + H + p | B | the blob (B = `blob_bytes`): each leaf at a 64-aligned offset |
| end - 32 | 32 | the sha256 of everything before it |

The header's `state` and `rng` hold trees of JSON values and tagged objects (R1.3): every dict
is `{"$dict": [[key, value], ...]}`, so a tag is never ambiguous. Tensors and arrays point into
the blob. Decoding always lands on the CPU; `load_state_dict` places the tensors."""

import hashlib
import itertools
import json
import math
import os
import platform
import random
import re
import struct
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from cosmiq._version import __version__
from cosmiq.runtime._errors import RefusedError

FORMAT = "cosmiq.checkpoint/1"
MAGIC = b"COSMIQCK"
VERSION = 1
PREFIX = 20
"""Bytes before the header: the magic, version, reserved and H."""
TRAILER = 32
"""The sha256 at the end."""
ALIGN = 64
MAX_BYTES = 32 * 1024 * 1024
"""The largest checkpoint: the site's storage `file_size_limit` (7b)."""
MAX_DEPTH = 64
"""The deepest JSON nesting a header may have."""
SAFE_INT = 2**53
"""Integers of this magnitude or more are written as `{"$int": "<decimal>"}`."""
MAX_INT_DIGITS = 4300
"""Python's own limit on turning a decimal string into an int."""
MAX_DIMS = 32
"""The most dimensions a tensor or array leaf may have (NumPy 1's own limit)."""

HEADER_KEYS = (
    "format",
    "step",
    "cosmiq",
    "torch",
    "numpy",
    "python",
    "deterministic",
    "unverified",
    "unverified_bypass_count",
    "blob_bytes",
    "state",
    "rng",
)
DETERMINISTIC_KEYS = ("algorithms", "warn_only", "cudnn_deterministic", "cudnn_benchmark")
RNG_KEYS = ("python", "numpy_legacy", "torch_cpu", "torch_cuda")
TENSOR_KEYS = ("dtype", "shape", "offset", "nbytes", "requires_grad", "parameter")
NDARRAY_KEYS = ("dtype", "shape", "offset", "nbytes")
TAGS = (
    "$int",
    "$f64",
    "$dict",
    "$tuple",
    "$tensor",
    "$ndarray",
    "$np_generator",
    "$torch_generator",
)

TORCH_DTYPES: dict[str, torch.dtype] = {
    "bool": torch.bool,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}
TORCH_NAMES = {dtype: name for name, dtype in TORCH_DTYPES.items()}
NUMPY_NAMES = (*(name for name in TORCH_DTYPES if name != "bfloat16"), "uint32", "uint64")
"""R1.3's dtypes less bfloat16, plus uint32 and uint64, which NumPy's legacy state (R1.4) and
the MT19937, Philox and SFC64 generators hold."""
GRAD_DTYPES = frozenset({"float16", "bfloat16", "float32", "float64", "complex64", "complex128"})
"""The dtypes whose tensors may require grad."""
BIT_GENERATORS = ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")
MT_WORDS = 624
"""Words of Mersenne Twister state (Python's `random` adds its index as a 625th)."""


@dataclass(frozen=True)
class Checkpoint:
    """A decoded checkpoint: `header` (format, step, versions, the determinism record,
    unverified and its count, blob_bytes), `state` (each `state=` key's value: a module's,
    optimizer's or scheduler's `state_dict()`, a generator, or the tree it was) and `rng`
    (python, numpy_legacy, torch_cpu, torch_cuda). Tensors are CPU copies."""

    header: dict[str, Any]
    state: dict[str, Any]
    rng: dict[str, Any]


def typename(value: object) -> str:
    kind = type(value)
    return kind.__name__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__name__}"


SHOWN = 80
"""The longest key or index a refusal shows of a path, in characters."""


class _At:
    """A place in a tree: a chain of (parent, part), one O(1) step per level, rendered
    (`state['a'][3]`) only when a refusal names it. So a long key over a long list costs no
    copying (code audit M4)."""

    __slots__ = ("literal", "parent", "part")

    def __init__(self, parent: "_At | None", part: object, literal: bool = False) -> None:
        self.parent = parent
        self.part = part
        self.literal = literal

    @classmethod
    def root(cls, name: str) -> "_At":
        return cls(None, name, True)

    def key(self, key: object) -> "_At":
        """The child at a dict's key or a list's index."""
        return _At(self, key)

    def then(self, text: str) -> "_At":
        """The child named by `text`, as written (".state")."""
        return _At(self, text, True)

    def __str__(self) -> str:
        parts: list[str] = []
        node: _At | None = self
        while node is not None:
            if node.literal:
                parts.append(str(node.part))
            else:
                shown = repr(node.part)
                parts.append(f"[{shown if len(shown) <= SHOWN else shown[: SHOWN - 3] + '...'}]")
            node = node.parent
        return "".join(reversed(parts))


def _refuse_type(path: object, value: object) -> RefusedError:
    return RefusedError("CHECKPOINT_TYPE", f"{path} is a {typename(value)}")


# --- what `state=` takes -------------------------------------------------------------------

_KINDS: tuple[tuple[str, type | tuple[type, ...]], ...] = (
    ("module", torch.nn.Module),
    ("optimizer", torch.optim.Optimizer),
    (
        "scheduler",
        (torch.optim.lr_scheduler.LRScheduler, torch.optim.lr_scheduler.ReduceLROnPlateau),
    ),
    ("torch_generator", torch.Generator),
    ("np_generator", np.random.Generator),
    ("dict", dict),
    ("list", list),
    ("tensor", torch.Tensor),
    ("ndarray", np.ndarray),
)


def kind_of(value: object, path: str) -> str:
    """The kind of a `state=` value, which says how it's saved and restored: "module",
    "optimizer", "scheduler" (their `state_dict()`), "torch_generator", "np_generator", or a
    tree restored in place ("dict", "list", "tensor", "ndarray"). Anything that can't be
    restored in place (an int, a tuple, ...) is CHECKPOINT_TYPE."""
    for kind, types in _KINDS:
        if isinstance(value, types):
            return kind
    raise RefusedError(
        "CHECKPOINT_TYPE",
        f"{path} is a {typename(value)}: a state= value must be restorable in place (a module, "
        "an optimizer, an LR scheduler, a torch or numpy generator, a dict, a list, a tensor or "
        "a numpy array)",
    )


def trees(state: Mapping[str, object]) -> dict[str, object]:
    """Each `state=` value as it's saved: a module's, optimizer's or scheduler's
    `state_dict()`, else the value itself."""
    out: dict[str, object] = {}
    for key, value in state.items():
        if kind_of(value, f"state[{key!r}]") in ("module", "optimizer", "scheduler"):
            out[key] = cast(Any, value).state_dict()
        else:
            out[key] = value
    return out


# --- the RNG states (R1.4) -------------------------------------------------------------------


def capture_rng() -> dict[str, object]:
    """Python's, NumPy's legacy, torch's CPU and (once CUDA is in use) every CUDA device's
    generator states. Reading them changes none."""
    legacy = np.random.get_state()
    if not isinstance(legacy, tuple):
        raise RefusedError(
            "CHECKPOINT_TYPE",
            "numpy's global RandomState isn't an MT19937 one, so its state can't be saved",
        )
    started = torch.cuda.is_initialized()  # type: ignore[no-untyped-call,unused-ignore]
    cuda = torch.cuda.get_rng_state_all() if started else None
    return {
        "python": random.getstate(),
        "numpy_legacy": legacy,
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": cuda,
    }


def restore_rng(rng: Mapping[str, Any]) -> None:
    """Set every saved generator state back. `torch_cuda: None` leaves CUDA alone."""
    cuda = rng["torch_cuda"]
    if cuda is not None and len(cuda) != torch.cuda.device_count():
        raise RefusedError(
            "CHECKPOINT_RNG_DEVICES",
            f"the checkpoint holds {len(cuda)} CUDA generator state(s), and this process "
            f"sees {torch.cuda.device_count()} device(s)",
        )
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy_legacy"])
    torch.set_rng_state(rng["torch_cpu"])
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


# --- encoding ------------------------------------------------------------------------------


def header_fields(step: int, bypass_count: int) -> dict[str, object]:
    """The header's fields from `step` to `unverified_bypass_count`, read now."""
    return {
        "step": step,
        "cosmiq": __version__,
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "python": platform.python_version(),
        "deterministic": {
            "algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        },
        "unverified": bypass_count > 0,
        "unverified_bypass_count": bypass_count,
    }


def _align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def _dumps(value: object) -> bytes:
    text = json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return text.encode("ascii")


def _int_json(value: int) -> object:
    return value if abs(value) < SAFE_INT else {"$int": str(value)}


class _Encoder:
    """Turns trees into JSON values plus the blob their tensors and arrays point into."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []
        self.size = 0

    def add(self, data: bytes, path: _At) -> int:
        """Place `data` in the blob at the next 64-aligned offset (0 when it's empty)."""
        if not data:
            return 0
        offset = _align(self.size)
        if offset + len(data) > MAX_BYTES:
            raise RefusedError(
                "CHECKPOINT_TOO_LARGE",
                f"{path} takes the checkpoint past {MAX_BYTES} bytes, the largest one stored",
            )
        self.parts.append(bytes(offset - self.size))
        self.parts.append(data)
        self.size = offset + len(data)
        return offset

    def tree(self, value: object, path: _At, nest: int = 0) -> object:
        if nest > MAX_DEPTH:
            raise RefusedError("CHECKPOINT_TYPE", f"{path} nests deeper than {MAX_DEPTH} levels")
        if value is None or type(value) in (bool, str):
            return value
        if isinstance(value, int) and type(value) is int:
            return _int_json(value)
        if isinstance(value, float) and type(value) is float:
            if math.isfinite(value):
                return value
            return {"$f64": struct.pack(">d", value).hex()}
        if isinstance(value, dict):
            pairs = []
            for key, item in value.items():
                pairs.append([self.key(key, path), self.tree(item, path.key(key), nest + 1)])
            return {"$dict": pairs}
        if isinstance(value, list | tuple) and type(value) in (list, tuple):
            items = [self.tree(item, path.key(i), nest + 1) for i, item in enumerate(value)]
            return items if type(value) is list else {"$tuple": items}
        if isinstance(value, torch.Tensor):
            return self.tensor(value, path)
        if isinstance(value, np.ndarray | np.generic):
            return self.ndarray(value, path)
        if isinstance(value, np.random.Generator):
            return self.np_generator(value, path, nest)
        if isinstance(value, torch.Generator):
            return self.torch_generator(value, path)
        raise _refuse_type(path, value)

    def key(self, key: object, path: _At) -> object:
        if isinstance(key, str) and type(key) is str:
            return key
        if isinstance(key, int) and type(key) is int:
            return _int_json(key)
        raise RefusedError("CHECKPOINT_TYPE", f"{path} has a {typename(key)} key, {key!r}")

    def tensor(self, value: torch.Tensor, path: _At) -> object:
        name = TORCH_NAMES.get(value.dtype)
        dense = value.layout == torch.strided and not value.is_meta and not value.is_nested
        plain = type(value) in (torch.Tensor, torch.nn.Parameter) and value.dim() <= MAX_DIMS
        if not plain or not dense or name is None:
            raise RefusedError(
                "CHECKPOINT_TYPE",
                f"{path} is a {typename(value)} ({value.dtype}, {value.layout}, "
                f"{value.device.type}): a checkpoint holds dense tensors of at most {MAX_DIMS} "
                f"dimensions, of {', '.join(TORCH_DTYPES)}",
            )
        data = tensor_bytes(value)
        return {
            "$tensor": {
                "dtype": name,
                "shape": list(value.shape),
                "offset": self.add(data, path),
                "nbytes": len(data),
                "requires_grad": bool(value.requires_grad),
                "parameter": isinstance(value, torch.nn.Parameter),
            }
        }

    def ndarray(self, value: object, path: _At) -> object:
        if type(value) is not np.ndarray and not isinstance(value, np.generic):
            raise _refuse_type(path, value)
        array = np.asarray(value)
        dtype = array.dtype
        if dtype.byteorder == ">" or dtype.name not in NUMPY_NAMES or array.ndim > MAX_DIMS:
            raise RefusedError(
                "CHECKPOINT_TYPE",
                f"{path} is a numpy array of dtype {dtype.str} with {array.ndim} dimensions: a "
                f"checkpoint holds little-endian {', '.join(NUMPY_NAMES)}, at most {MAX_DIMS} "
                "dimensions",
            )
        data = array.astype(dtype.newbyteorder("<"), copy=False).tobytes(order="C")
        return {
            "$ndarray": {
                "dtype": dtype.name,
                "shape": list(array.shape),
                "offset": self.add(data, path),
                "nbytes": len(data),
            }
        }

    def np_generator(self, value: np.random.Generator, path: _At, nest: int) -> object:
        bit_generator = value.bit_generator
        name = type(bit_generator).__name__
        if name not in BIT_GENERATORS or type(bit_generator) is not getattr(np.random, name):
            raise RefusedError(
                "CHECKPOINT_TYPE",
                f"{path} is a numpy Generator over a {typename(bit_generator)}: a checkpoint "
                f"holds {', '.join(BIT_GENERATORS)}",
            )
        state = self.tree(bit_generator.state, path.then(".bit_generator.state"), nest + 2)
        return {"$np_generator": {"bit_generator": name, "state": state}}

    def torch_generator(self, value: torch.Generator, path: _At) -> object:
        if value.device.type != "cpu":
            raise RefusedError(
                "CHECKPOINT_TYPE",
                f"{path} is a {value.device.type} torch.Generator: a checkpoint holds CPU "
                "generators (each CUDA device's state is saved with the run's RNG states)",
            )
        state = self.tensor(value.get_state(), path.then(".get_state()"))
        return {"$torch_generator": {"device": "cpu", "state": state}}


def tensor_bytes(value: torch.Tensor) -> bytes:
    """A tensor's values, C order, little-endian, from a CPU copy (the tensor is untouched)."""
    flat = value.detach().cpu().resolve_conj().resolve_neg().contiguous()
    if flat.dtype == torch.bfloat16:  # numpy has no bfloat16: the same 2 bytes as int16
        flat = flat.view(torch.int16)
    array = flat.numpy()
    return array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes(order="C")


def encode(
    state: Mapping[str, object], rng: Mapping[str, object], header: Mapping[str, object]
) -> bytes:
    """A checkpoint's bytes. `state` maps each `state=` key to its tree (`trees()`), `rng` is
    `capture_rng()`'s, `header` is `header_fields()`'. CHECKPOINT_TYPE for a value of a kind
    R1.3 doesn't list, CHECKPOINT_TOO_LARGE past 32 MiB."""
    encoder = _Encoder()
    state_tree = encoder.tree(dict(state), _At.root("state"))
    rng_tree = {key: encoder.tree(rng[key], _At.root(f"rng[{key!r}]"), 1) for key in RNG_KEYS}
    doc: dict[str, object] = {"format": FORMAT}
    for key in HEADER_KEYS[1:9]:
        doc[key] = header[key]
    doc["blob_bytes"] = encoder.size
    doc["state"] = state_tree
    doc["rng"] = rng_tree
    if _nesting(doc) > MAX_DEPTH:
        raise RefusedError(
            "CHECKPOINT_TYPE", f"the state nests deeper than a checkpoint's {MAX_DEPTH} levels"
        )
    text = _dumps(doc)
    pad = _align(PREFIX + len(text)) - PREFIX - len(text)
    body = b"".join(
        [MAGIC, struct.pack("<HHQ", VERSION, 0, len(text)), text, bytes(pad), *encoder.parts]
    )
    if len(body) + TRAILER > MAX_BYTES:
        raise RefusedError(
            "CHECKPOINT_TOO_LARGE",
            f"the checkpoint would be {len(body) + TRAILER} bytes, past {MAX_BYTES}",
        )
    return body + hashlib.sha256(body).digest()


def digest(value: object, path: str = "state") -> str:
    """The sha256 of a tree's encoding: equal for bitwise-equal trees, so the state saved at a
    boundary, the decoded checkpoint and the state restored from it can be compared."""
    encoder = _Encoder()
    tree = encoder.tree(value, _At.root(path))
    hasher = hashlib.sha256(_dumps(tree))
    for part in encoder.parts:
        hasher.update(part)
    return hasher.hexdigest()


# --- decoding (R1.5) -----------------------------------------------------------------------


def read(path: str | os.PathLike[str]) -> bytes:
    """A checkpoint file's bytes: CHECKPOINT_TOO_LARGE past 32 MiB, before reading it."""
    size = os.stat(path).st_size
    if size > MAX_BYTES:
        raise _too_large(size)
    with open(path, "rb") as file:
        data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:  # it grew since the stat
        raise _too_large(len(data))
    return bytes(data)


def _too_large(size: int) -> RefusedError:
    return RefusedError(
        "CHECKPOINT_TOO_LARGE", f"{size} bytes: a checkpoint is at most {MAX_BYTES} bytes"
    )


def load_checkpoint(source: str | os.PathLike[str] | bytes) -> Checkpoint:
    """Decode a checkpoint, from a file or from its bytes, onto the CPU. R1.5's rules are
    checked in order: size, magic, version, sha256, header, total size, leaves; the first that
    fails names the refusal (CHECKPOINT_TOO_LARGE, _TRUNCATED, _MAGIC, _VERSION, _SHA256,
    _HEADER, _LEAF)."""
    if isinstance(source, bytes):
        return decode(source)
    return decode(read(source))


def decode(data: bytes) -> Checkpoint:
    size = len(data)
    if size > MAX_BYTES:
        raise _too_large(size)
    if size < PREFIX + TRAILER:
        raise RefusedError("CHECKPOINT_TRUNCATED", f"{size} bytes, under the smallest checkpoint")
    (length,) = struct.unpack_from("<Q", data, 12)
    if size < PREFIX + length + TRAILER:
        raise RefusedError(
            "CHECKPOINT_TRUNCATED", f"{size} bytes, too few for a {length}-byte header"
        )
    if data[:8] != MAGIC:
        raise RefusedError("CHECKPOINT_MAGIC", f"it starts with {data[:8]!r}, not {MAGIC!r}")
    version, reserved = struct.unpack_from("<HH", data, 8)
    if version != VERSION or reserved != 0:
        raise RefusedError(
            "CHECKPOINT_VERSION", f"version {version}, reserved {reserved}: this reads 1 and 0"
        )
    if hashlib.sha256(data[: size - TRAILER]).digest() != data[size - TRAILER :]:
        raise RefusedError("CHECKPOINT_SHA256", "its sha256 doesn't match its bytes")
    doc = _header(data[PREFIX : PREFIX + length])
    blob_start = _align(PREFIX + length)
    blob_bytes: int = doc["blob_bytes"]
    if size != blob_start + blob_bytes + TRAILER:
        raise RefusedError(
            "CHECKPOINT_TRUNCATED",
            f"{size} bytes, where its header and {blob_bytes}-byte blob make "
            f"{blob_start + blob_bytes + TRAILER}",
        )
    _check_leaves(doc, blob_bytes)
    builder = _Builder(memoryview(data)[blob_start : blob_start + blob_bytes])
    try:
        state = builder.build(doc["state"], _At.root("state"))
        rng = {key: builder.build(doc["rng"][key], _At.root(f"rng[{key!r}]")) for key in RNG_KEYS}
    except (ValueError, TypeError, OverflowError, RuntimeError, IndexError, KeyError) as error:
        raise RefusedError("CHECKPOINT_HEADER", f"a leaf doesn't decode: {error}") from None
    header = {key: doc[key] for key in HEADER_KEYS[:10]}
    return Checkpoint(header=header, state=state, rng=rng)


_END = object()
_PLAIN = (bool, str, int, float)
"""The types of a parsed JSON value that hold nothing below them (None aside)."""


def _nesting(value: object) -> int:
    """How deep a parsed JSON value's objects and arrays nest (the top one is 1), walked with a
    stack of iterators, so memory grows with the depth only (m16); it stops past MAX_DEPTH."""
    deepest = 0
    stack: list[Iterator[object]] = [iter((value,))]
    while stack:
        node = next(stack[-1], _END)
        if node is _END:
            stack.pop()
        elif isinstance(node, dict | list):
            stack.append(iter(node.values() if isinstance(node, dict) else node))
            deepest = max(deepest, len(stack) - 1)
            if deepest > MAX_DEPTH:
                break
    return deepest


class _HeaderError(ValueError):
    """A header rule broken while checking (turned into CHECKPOINT_HEADER)."""


def _expect(condition: bool, rule: str, *args: object) -> None:
    """Raise `rule` unless `condition` holds. It's formatted with `args` (paths) only then, so a
    check that passes builds no message."""
    if not condition:
        raise _HeaderError(rule.format(*args) if args else rule)


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key appears twice in one object")
    return out


def _constant(name: str) -> object:
    raise ValueError(f"{name} isn't JSON")


def _float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} overflows a float")
    return value


def _int(text: str) -> int:
    if len(text.lstrip("-")) > 16:  # past 2**53 by its length, before int()'s conversion (m17)
        raise ValueError(f"a plain number of {len(text)} characters is past 2**53")
    value = int(text)
    if abs(value) >= SAFE_INT:
        raise ValueError(f"{text} is a plain number past 2**53")
    return value


def _header(raw: bytes) -> dict[str, Any]:
    """The header, parsed in one linear pass (json's own parser, which refuses nesting past
    Python's recursion limit with a RecursionError), then its depth and schema checked."""
    try:
        doc = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=_constant,
            parse_float=_float,
            parse_int=_int,
        )
    except (ValueError, RecursionError) as error:  # UnicodeDecodeError, JSONDecodeError too
        raise RefusedError("CHECKPOINT_HEADER", f"not valid JSON: {error}") from None
    if _nesting(doc) > MAX_DEPTH:
        raise RefusedError("CHECKPOINT_HEADER", f"it nests deeper than {MAX_DEPTH} levels")
    try:
        _check_header(doc)
    except _HeaderError as error:
        raise RefusedError("CHECKPOINT_HEADER", str(error)) from None
    return cast(dict[str, Any], doc)


def _check_header(doc: object) -> None:
    if not isinstance(doc, dict) or tuple(doc) != HEADER_KEYS:
        found = list(doc) if isinstance(doc, dict) else type(doc).__name__
        raise _HeaderError(f"its keys are {found}, not {list(HEADER_KEYS)} in that order")
    _expect(doc["format"] == FORMAT, f"format is {FORMAT!r}")
    for key in ("step", "unverified_bypass_count", "blob_bytes"):
        _expect(_count(doc[key]), f"{key} is a whole number >= 0")
    for key in ("cosmiq", "torch", "numpy", "python"):
        _expect(type(doc[key]) is str, f"{key} is a string")
    flags = doc["deterministic"]
    _expect(
        isinstance(flags, dict)
        and tuple(flags) == DETERMINISTIC_KEYS
        and all(type(v) is bool for v in flags.values()),
        f"deterministic holds the booleans {list(DETERMINISTIC_KEYS)}",
    )
    _expect(
        doc["unverified"] is (doc["unverified_bypass_count"] > 0),
        "unverified is true exactly when unverified_bypass_count is > 0",
    )
    state = doc["state"]
    _expect(_is_tag(state, "$dict"), "state is a $dict")
    _check_tree(state, _At.root("state"))
    _expect(all(type(pair[0]) is str for pair in state["$dict"]), "state's keys are strings")
    _check_rng(doc["rng"])


def _count(value: object) -> bool:
    return isinstance(value, int) and type(value) is int and value >= 0


def _is_tag(node: object, tag: str) -> bool:
    return isinstance(node, dict) and tuple(node) == (tag,)


def _check_tree(node: object, path: _At) -> None:
    """R1.3's schema: plain JSON values, and objects that are exactly one known tag."""
    if node is None or type(node) in _PLAIN:
        return
    if isinstance(node, list):
        for i, item in enumerate(node):
            if item is not None and type(item) not in _PLAIN:
                _check_tree(item, path.key(i))
        return
    if not isinstance(node, dict) or len(node) != 1:
        raise _HeaderError(f"{path} is a value or one tag")
    ((tag, body),) = node.items()
    _expect(tag in TAGS, "{0} has an unknown tag {1!r}", path, tag)
    _CHECKS[tag](body, path)


def _check_int(body: object, path: _At) -> None:
    _expect(
        isinstance(body, str)
        and re.fullmatch(r"-?[1-9][0-9]*", body) is not None
        and len(body) <= MAX_INT_DIGITS
        and abs(int(body)) >= SAFE_INT,
        "{0}: a $int is the decimal of an integer of magnitude >= 2**53",
        path,
    )


def _check_f64(body: object, path: _At) -> None:
    _expect(
        isinstance(body, str)
        and re.fullmatch(r"[0-9a-f]{16}", body) is not None
        and not math.isfinite(struct.unpack(">d", bytes.fromhex(body))[0]),
        "{0}: a $f64 is the 16 hex digits of a NaN or an infinity",
        path,
    )


def _check_dict(body: object, path: _At) -> None:
    if not isinstance(body, list):
        raise _HeaderError(f"{path}: a $dict holds a list of [key, value] pairs")
    keys: set[tuple[str, object]] = set()
    for i, pair in enumerate(body):
        if not isinstance(pair, list) or len(pair) != 2:
            raise _HeaderError(f"{path.key(i)} is a [key, value] pair")
        key, value = pair
        if _is_tag(key, "$int"):
            _check_int(key["$int"], path.key(i).then("'s key"))
            name: tuple[str, object] = ("int", int(key["$int"]))
        else:
            _expect(type(key) in (str, int), "{0}'s key is a string or an integer", path.key(i))
            name = (type(key).__name__, key)
        _expect(name not in keys, "{0} has the key {1!r} twice", path, name[1])
        keys.add(name)
        _check_tree(value, path.key(name[1]))


def _check_tuple(body: object, path: _At) -> None:
    _expect(isinstance(body, list), "{0}: a $tuple holds a list", path)
    _check_tree(body, path)


def _check_array(body: object, path: _At, keys: tuple[str, ...], dtypes: tuple[str, ...]) -> None:
    _expect(
        isinstance(body, dict)
        and tuple(body) == keys
        and body["dtype"] in dtypes
        and isinstance(body["shape"], list)
        and len(body["shape"]) <= MAX_DIMS
        and all(_count(n) for n in body["shape"])
        and _count(body["offset"])
        and _count(body["nbytes"]),
        "{0}: an array leaf holds {1}, with a known dtype, at most {2} dimensions and counts",
        path,
        list(keys),
        MAX_DIMS,
    )


def _check_tensor(body: object, path: _At) -> None:
    _check_array(body, path, TENSOR_KEYS, tuple(TORCH_DTYPES))
    fields = cast(dict[str, Any], body)
    _expect(
        type(fields["requires_grad"]) is bool and type(fields["parameter"]) is bool,
        "{0}: requires_grad and parameter are booleans",
        path,
    )
    _expect(
        not fields["requires_grad"] or fields["dtype"] in GRAD_DTYPES,
        "{0}: only floating-point and complex tensors require grad",
        path,
    )


def _check_ndarray(body: object, path: _At) -> None:
    _check_array(body, path, NDARRAY_KEYS, NUMPY_NAMES)


def _check_np_generator(body: object, path: _At) -> None:
    if (
        not isinstance(body, dict)
        or tuple(body) != ("bit_generator", "state")
        or body["bit_generator"] not in BIT_GENERATORS
    ):
        raise _HeaderError(
            f"{path}: a $np_generator holds bit_generator (one of {list(BIT_GENERATORS)}) and state"
        )
    _check_tree(body["state"], path.then(".state"))


def _check_torch_generator(body: object, path: _At) -> None:
    if not isinstance(body, dict) or tuple(body) != ("device", "state") or body["device"] != "cpu":
        raise _HeaderError(f"{path}: a $torch_generator holds device 'cpu' and state")
    _check_tree(body["state"], path.then(".state"))
    _expect(_is_bytes_tensor(body["state"]), "{0}.state is a uint8 vector", path)


def _is_bytes_tensor(node: object) -> bool:
    """A checked $tensor of uint8 with one dimension (a generator's state)."""
    if not _is_tag(node, "$tensor"):
        return False
    body = cast(dict[str, Any], node)["$tensor"]
    return bool(body["dtype"] == "uint8" and len(body["shape"]) == 1)


_CHECKS: dict[str, Callable[[object, _At], None]] = {
    "$int": _check_int,
    "$f64": _check_f64,
    "$dict": _check_dict,
    "$tuple": _check_tuple,
    "$tensor": _check_tensor,
    "$ndarray": _check_ndarray,
    "$np_generator": _check_np_generator,
    "$torch_generator": _check_torch_generator,
}


def _check_rng(rng: object) -> None:
    if not isinstance(rng, dict) or tuple(rng) != RNG_KEYS:
        raise _HeaderError(f"rng holds {list(RNG_KEYS)} in that order")
    for key in RNG_KEYS:
        _check_tree(rng[key], _At.root(f"rng[{key!r}]"))
    python = rng["python"]
    _expect(
        _is_tag(python, "$tuple")
        and len(python["$tuple"]) == 3
        and python["$tuple"][0] == 3
        and _is_tag(python["$tuple"][1], "$tuple")
        and len(python["$tuple"][1]["$tuple"]) == MT_WORDS + 1
        and all(_count(n) and n < 2**32 for n in python["$tuple"][1]["$tuple"])
        and python["$tuple"][1]["$tuple"][-1] <= MT_WORDS
        and (python["$tuple"][2] is None or type(python["$tuple"][2]) is float),
        "rng['python'] is random.getstate()'s (3, 624 words < 2**32 and an index <= 624, gauss)",
    )
    legacy = rng["numpy_legacy"]
    _expect(
        _is_tag(legacy, "$tuple")
        and len(legacy["$tuple"]) == 5
        and legacy["$tuple"][0] == "MT19937"
        and _is_tag(legacy["$tuple"][1], "$ndarray")
        and legacy["$tuple"][1]["$ndarray"]["dtype"] == "uint32"
        and legacy["$tuple"][1]["$ndarray"]["shape"] == [MT_WORDS]
        and _count(legacy["$tuple"][2])
        and legacy["$tuple"][2] <= MT_WORDS
        and legacy["$tuple"][3] in (0, 1)
        and type(legacy["$tuple"][3]) is int
        and type(legacy["$tuple"][4]) is float,
        "rng['numpy_legacy'] is numpy.random.get_state()'s (MT19937, 624 words, pos, gauss)",
    )
    _expect(
        _is_bytes_tensor(rng["torch_cpu"])
        and rng["torch_cpu"]["$tensor"]["shape"] == [torch.get_rng_state().numel()],
        f"rng['torch_cpu'] is torch's CPU generator state, {torch.get_rng_state().numel()} bytes",
    )
    cuda = rng["torch_cuda"]
    _expect(
        cuda is None or (isinstance(cuda, list) and all(_is_bytes_tensor(t) for t in cuda)),
        "rng['torch_cuda'] is null or a list of uint8 vectors",
    )


def _leaves(node: object, path: _At) -> Iterator[tuple[_At, dict[str, Any], int]]:
    """Every array leaf of a checked tree: (path, its fields, its itemsize)."""
    if isinstance(node, list):
        for i, item in enumerate(node):
            if isinstance(item, list | dict):
                yield from _leaves(item, path.key(i))
    elif isinstance(node, dict):
        ((tag, body),) = node.items()
        if tag == "$tensor":
            yield path, body, torch.empty(0, dtype=TORCH_DTYPES[body["dtype"]]).element_size()
        elif tag == "$ndarray":
            yield path, body, np.dtype(body["dtype"]).itemsize
        elif tag == "$dict":
            for key, value in body:
                if isinstance(value, list | dict):
                    yield from _leaves(value, path.key(_key(key)))
        elif tag == "$tuple":
            yield from _leaves(body, path)
        elif tag in ("$np_generator", "$torch_generator"):
            yield from _leaves(body["state"], path.then(".state"))


def _check_leaves(doc: dict[str, Any], blob_bytes: int) -> None:
    sections = [
        (_At.root("state"), doc["state"]),
        *((_At.root(f"rng[{k!r}]"), doc["rng"][k]) for k in RNG_KEYS),
    ]
    spans: list[tuple[int, int, _At]] = []
    for name, section in sections:
        for path, body, itemsize in _leaves(section, name):
            offset, nbytes = body["offset"], body["nbytes"]
            if offset % ALIGN:
                raise RefusedError("CHECKPOINT_LEAF", f"{path} starts at {offset}, not 64-aligned")
            if offset + nbytes > blob_bytes:
                raise RefusedError(
                    "CHECKPOINT_LEAF",
                    f"{path} ends at {offset + nbytes}, past the blob's {blob_bytes} bytes",
                )
            if nbytes != math.prod(body["shape"]) * itemsize:
                raise RefusedError(
                    "CHECKPOINT_LEAF",
                    f"{path} has {nbytes} bytes for shape {body['shape']} of {body['dtype']}",
                )
            if nbytes:
                spans.append((offset, offset + nbytes, path))
    spans.sort(key=lambda span: (span[0], span[1]))
    for (_, end, first), (start, _, second) in itertools.pairwise(spans):
        if start < end:
            raise RefusedError("CHECKPOINT_LEAF", f"{second} overlaps {first} in the blob")


class _Builder:
    """Python values from a checked tree: CPU tensors and arrays copied out of the blob."""

    def __init__(self, blob: memoryview) -> None:
        self.blob = blob

    def build(self, node: object, path: _At) -> Any:
        if isinstance(node, list):
            return [
                item if item is None or type(item) in _PLAIN else self.build(item, path.key(i))
                for i, item in enumerate(node)
            ]
        if not isinstance(node, dict):
            return node
        ((tag, body),) = node.items()
        if tag == "$int":
            return int(body)
        if tag == "$f64":
            return struct.unpack(">d", bytes.fromhex(body))[0]
        if tag == "$dict":
            return {_key(key): self.build(value, path.key(_key(key))) for key, value in body}
        if tag == "$tuple":
            return tuple(self.build(body, path))
        if tag == "$tensor":
            return self.tensor(body)
        if tag == "$ndarray":
            return self.array(body["dtype"], body)
        if tag == "$np_generator":
            return self.np_generator(body, path)
        return self.torch_generator(body, path)

    def array(self, name: str, body: dict[str, Any]) -> "np.ndarray[Any, Any]":
        count = math.prod(body["shape"])
        if count == 0:
            return np.zeros(body["shape"], dtype=np.dtype(name))
        little = np.dtype(name).newbyteorder("<")
        flat = np.frombuffer(self.blob, dtype=little, count=count, offset=body["offset"])
        return flat.reshape(body["shape"]).astype(np.dtype(name), copy=True)

    def tensor(self, body: dict[str, Any]) -> torch.Tensor:
        name = body["dtype"]
        if name == "bfloat16":
            value = torch.from_numpy(self.array("int16", body)).view(torch.bfloat16)
        else:
            value = torch.from_numpy(self.array(name, body))
        if body["parameter"]:
            return torch.nn.Parameter(value, requires_grad=body["requires_grad"])
        return value.requires_grad_(body["requires_grad"])

    def np_generator(self, body: dict[str, Any], path: _At) -> np.random.Generator:
        name = body["bit_generator"]
        generator = np.random.Generator(getattr(np.random, name)())
        try:
            generator.bit_generator.state = self.build(body["state"], path.then(".state"))
        except (TypeError, ValueError, KeyError, OverflowError) as error:
            raise RefusedError(
                "CHECKPOINT_HEADER", f"{path}: not a {name} state ({error})"
            ) from None
        return generator

    def torch_generator(self, body: dict[str, Any], path: _At) -> torch.Generator:
        generator = torch.Generator()
        try:
            generator.set_state(self.tensor(body["state"]["$tensor"]))
        except RuntimeError as error:
            raise RefusedError(
                "CHECKPOINT_HEADER", f"{path}: not a CPU generator's state ({error})"
            ) from None
        return generator


def _key(key: object) -> object:
    return int(cast(dict[str, str], key)["$int"]) if isinstance(key, dict) else key


def write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path` whole: a temporary file beside it (`<name>.tmp`), flushed and
    synced, renamed over it, then the directory synced."""
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
