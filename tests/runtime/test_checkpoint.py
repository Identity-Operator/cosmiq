"""`cosmiq.checkpoint/1` (contracts R1; exit E3's decoder half): every leaf kind and RNG state
round-trips bitwise, every refusal fires by its code, R1.5's checks run in R1.5's order, and the
runtime holds no pickle."""

import ast
import copy
import enum
import gc
import hashlib
import io
import json
import math
import random
import struct
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import coverage
import numpy as np
import pytest
import torch

from cosmiq.runtime import RefusedError, load_checkpoint
from cosmiq.runtime import _checkpoint as ck

RUNTIME = Path(ck.__file__).parent
NAN_BITS = "7ff8000000000123"  # a NaN with a payload


def checkpoint(state: dict[str, object], step: int = 3, bypasses: int = 0) -> bytes:
    return ck.encode(ck.trees(state), ck.capture_rng(), ck.header_fields(step, bypasses))


def split(data: bytes) -> tuple[dict[str, Any], bytes]:
    """A checkpoint's header (as parsed, in order) and its blob."""
    (length,) = struct.unpack_from("<Q", data, 12)
    doc: dict[str, Any] = json.loads(data[20 : 20 + length])
    start = -(-(20 + length) // 64) * 64
    return doc, data[start:-32]


def craft(doc: dict[str, Any] | bytes, blob: bytes = b"", *, version: int = 1) -> bytes:
    """A checkpoint with this header and blob, and a right sha256."""
    text = doc if isinstance(doc, bytes) else json.dumps(doc, separators=(",", ":")).encode()
    pad = -(-(20 + len(text)) // 64) * 64 - 20 - len(text)
    body = b"COSMIQCK" + struct.pack("<HHQ", version, 0, len(text)) + text + bytes(pad) + blob
    return body + hashlib.sha256(body).digest()


def refused(code: str, data: bytes) -> None:
    with pytest.raises(RefusedError) as caught:
        load_checkpoint(data)
    assert caught.value.code == code, caught.value


def every_leaf() -> dict[str, object]:
    tensors: dict[str, object] = {
        name: torch.arange(6).reshape(2, 3).to(dtype) for name, dtype in ck.TORCH_DTYPES.items()
    }
    arrays: dict[str, object] = {
        name: np.arange(6).reshape(3, 2).astype(name) for name in ck.NUMPY_NAMES
    }
    return {
        "plain": {
            "none": None,
            "yes": True,
            "text": "π \udc80",  # a lone surrogate survives the ASCII header
            "small": -(2**53) + 1,
            "edge": 2**53,
            "negative_edge": -(2**53),
            "huge": 2**100,
            "float": 0.1,
            "minus_zero": -0.0,
            "nan": struct.unpack(">d", bytes.fromhex(NAN_BITS))[0],
            "inf": math.inf,
            "minus_inf": -math.inf,
            3: "an int key",
            2**60: "a big int key",
            "list": [1, [2, [3]]],
            "tuple": (1, (2.5, None), ()),
        },
        "tensors": tensors,
        "arrays": arrays,
        "odd": {
            "zero_d": torch.tensor(1.5, dtype=torch.float64),
            "empty": torch.zeros(0, 3),
            "strided": torch.arange(12.0).reshape(3, 4).t(),
            "conj": torch.tensor([1 + 2j, 3 - 4j]).conj(),
            "parameter": torch.nn.Parameter(torch.ones(2, dtype=torch.float64)),
            "frozen": torch.nn.Parameter(torch.ones(2), requires_grad=False),
            "grad": torch.ones(2, requires_grad=True),
            "scalar": np.float32(2.5),
            "flag": np.bool_(True),
            "array_zero_d": np.array(7, dtype=np.int16),
            "array_empty": np.zeros((2, 0)),
            "array_strided": np.arange(12.0).reshape(3, 4)[:, ::2],
        },
        "generators": {
            "torch": torch.Generator().manual_seed(11),
            **{
                name: np.random.Generator(getattr(np.random, name)(13))
                for name in ck.BIT_GENERATORS
            },
        },
    }


def test_every_leaf_kind_round_trips_bitwise() -> None:
    state = every_leaf()
    data = checkpoint(state)
    loaded = load_checkpoint(data)
    assert ck.digest(loaded.state) == ck.digest(ck.trees(state))
    plain = loaded.state["plain"]
    assert plain["huge"] == 2**100
    assert plain["edge"] == 2**53
    assert plain["negative_edge"] == -(2**53)
    assert math.copysign(1.0, plain["minus_zero"]) == -1.0
    assert struct.pack(">d", plain["nan"]).hex() == NAN_BITS
    assert plain["inf"] == math.inf
    assert plain["minus_inf"] == -math.inf
    assert plain[3] == "an int key"
    assert plain[2**60] == "a big int key"
    assert plain["tuple"] == (1, (2.5, None), ())
    assert plain["list"] == [1, [2, [3]]]
    assert plain["text"] == "π \udc80"
    for name, dtype in ck.TORCH_DTYPES.items():
        tensor = loaded.state["tensors"][name]
        assert tensor.dtype == dtype
        assert tensor.device.type == "cpu"
        assert torch.equal(tensor, torch.arange(6).reshape(2, 3).to(dtype))
    for name in ck.NUMPY_NAMES:
        array = loaded.state["arrays"][name]
        assert array.dtype == np.dtype(name)
        assert np.array_equal(array, np.arange(6).reshape(3, 2).astype(name))
    odd = loaded.state["odd"]
    assert isinstance(odd["parameter"], torch.nn.Parameter)
    assert odd["parameter"].requires_grad
    assert isinstance(odd["frozen"], torch.nn.Parameter)
    assert not odd["frozen"].requires_grad
    assert odd["grad"].requires_grad
    assert not isinstance(odd["grad"], torch.nn.Parameter)
    assert torch.equal(odd["conj"], torch.tensor([1 - 2j, 3 + 4j]))
    assert torch.equal(odd["strided"], torch.arange(12.0).reshape(3, 4).t())
    assert odd["scalar"].shape == ()
    assert odd["scalar"].dtype == np.float32
    assert odd["array_empty"].shape == (2, 0)
    assert odd["empty"].shape == (0, 3)
    original = state["generators"]
    assert isinstance(original, dict)
    for name, generator in loaded.state["generators"].items():
        if name == "torch":
            assert torch.equal(
                torch.rand(4, generator=generator), torch.rand(4, generator=original[name])
            )
        else:
            assert generator.random() == original[name].random()
    assert loaded.header["step"] == 3
    assert loaded.header["format"] == ck.FORMAT
    assert list(loaded.header) == list(ck.HEADER_KEYS[:10])
    assert loaded.header["unverified"] is False


def global_draws() -> tuple[float, float, float, float]:
    first = random.random()  # noqa: S311 (a test's draw)
    return first, random.gauss(0.0, 1.0), np.random.random(), float(np.random.standard_normal())


def test_the_global_generators_round_trip_and_restore() -> None:
    random.gauss(0.0, 1.0)  # caches a second value: gauss_next is a float
    np.random.standard_normal()  # numpy's legacy has_gauss
    data = checkpoint({})
    after = global_draws()
    after_torch = torch.rand(5)
    loaded = load_checkpoint(data)
    assert loaded.rng["torch_cuda"] is None
    ck.restore_rng(loaded.rng)
    again = global_draws()
    assert again == after
    assert torch.equal(torch.rand(5), after_torch)


def test_cuda_generator_states_are_saved_and_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [torch.get_rng_state()])
    loaded = load_checkpoint(checkpoint({}))
    assert len(loaded.rng["torch_cuda"]) == 1
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RefusedError, match="CHECKPOINT_RNG_DEVICES"):
        ck.restore_rng(loaded.rng)
    restored: list[object] = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.append)
    ck.restore_rng(loaded.rng)
    assert len(restored) == 1


def test_a_non_mt19937_global_numpy_state_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(np.random, "get_state", lambda: {"bit_generator": "PCG64"})
    with pytest.raises(RefusedError, match="CHECKPOINT_TYPE"):
        ck.capture_rng()


class Small(enum.IntEnum):
    ONE = 1


class Text(str):
    __slots__ = ()


class Items(list[int]):
    pass


def foreign_generator() -> object:
    generator = mock.Mock(spec=np.random.Generator)
    generator.bit_generator = object()
    return generator


@pytest.mark.parametrize(
    "value",
    [
        object(),
        {1, 2},
        b"bytes",
        Small.ONE,
        Text("x"),
        Items([1]),
        torch.zeros(3).to_sparse(),
        torch.zeros(2, device="meta"),
        torch.zeros(2, dtype=torch.float8_e4m3fn),
        np.zeros(2, dtype=">f8"),
        np.array([object()]),
        np.zeros(2, dtype=[("a", "i4")]),
        np.array(["text"]),
        np.ma.masked_array([1, 2]),
        foreign_generator(),
        {1.5: "a float key"},
        {True: "a bool key"},
    ],
    ids=lambda value: type(value).__name__,
)
def test_a_value_of_another_kind_is_refused(value: object) -> None:
    with pytest.raises(RefusedError) as caught:
        checkpoint({"value": [value]})
    assert caught.value.code == "CHECKPOINT_TYPE"
    assert "state['value'][0]" in caught.value.detail


def test_a_cuda_generator_is_refused() -> None:
    generator = mock.Mock(spec=torch.Generator)
    generator.device = torch.device("cuda", 0)
    states: list[dict[str, object]] = [{"gen": generator}, {"gens": [generator]}]
    for state in states:
        with pytest.raises(RefusedError, match=r"CHECKPOINT_TYPE.*a cuda torch.Generator"):
            checkpoint(state)


def test_state_values_must_be_restorable_in_place() -> None:
    for value in (3, 1.5, "text", (1, 2), None):
        with pytest.raises(RefusedError, match=r"CHECKPOINT_TYPE.*restorable in place"):
            ck.trees({"value": value})
    module = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    out = ck.trees({"m": module, "o": optimizer, "s": scheduler, "p": plateau, "d": {"a": 1}})
    weights = out["m"]
    assert isinstance(weights, dict)
    assert set(weights) == {"weight", "bias"}
    assert out["d"] == {"a": 1}
    load_checkpoint(ck.encode(out, ck.capture_rng(), ck.header_fields(0, 0)))  # inf in plateau


def test_nesting_past_64_levels_is_refused_by_both_ends() -> None:
    def nested(levels: int) -> object:
        value: object = 1
        for _ in range(levels):
            value = [value]
        return value

    deep = load_checkpoint(checkpoint({"a": nested(60)}))  # 64 levels of JSON
    assert deep.state["a"] == nested(60)
    with pytest.raises(RefusedError, match=r"CHECKPOINT_TYPE.*64 levels"):
        checkpoint({"a": nested(61)})
    with pytest.raises(RefusedError, match=r"CHECKPOINT_TYPE.*nests deeper"):
        checkpoint({"a": nested(70)})
    doc, blob = split(checkpoint({"a": [1]}))
    doc["state"] = {"$dict": [["a", nested(61)]]}
    refused("CHECKPOINT_HEADER", craft(doc, blob))
    refused("CHECKPOINT_HEADER", craft(b"[" * 100_000 + b"]" * 100_000))


def test_too_large_is_refused_writing_and_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RefusedError, match="CHECKPOINT_TOO_LARGE"):
        checkpoint({"big": torch.zeros(ck.MAX_BYTES // 8 + 1, dtype=torch.float64)})
    with pytest.raises(RefusedError, match=r"CHECKPOINT_TOO_LARGE.*would be"):
        # the blob fits; with the header (Python's RNG state alone is ~7 kB) the file doesn't
        checkpoint({"big": torch.zeros(ck.MAX_BYTES - 10_000, dtype=torch.uint8)})
    refused("CHECKPOINT_TOO_LARGE", b"\0" * (ck.MAX_BYTES + 1))
    sparse = tmp_path / "33mib.ckpt"
    with sparse.open("wb") as file:
        file.truncate(33 * 1024 * 1024)

    def never(*args: object, **kwargs: object) -> object:
        raise AssertionError("read before the size check")

    monkeypatch.setattr(ck, "open", never, raising=False)
    with pytest.raises(RefusedError, match="CHECKPOINT_TOO_LARGE"):
        load_checkpoint(sparse)
    small = tmp_path / "small.ckpt"
    small.write_bytes(b"x")
    monkeypatch.setattr(
        ck, "open", lambda *a, **k: io.BytesIO(b"x" * (ck.MAX_BYTES + 1)), raising=False
    )
    with pytest.raises(RefusedError, match="CHECKPOINT_TOO_LARGE"):
        load_checkpoint(small)


def test_a_file_reads_as_its_bytes(tmp_path: Path) -> None:
    data = checkpoint({"x": torch.ones(2)})
    path = tmp_path / "x.ckpt"
    ck.write_bytes(path, data)
    assert path.read_bytes() == data
    assert not (tmp_path / "x.ckpt.tmp").exists()
    assert torch.equal(load_checkpoint(path).state["x"], torch.ones(2))
    assert torch.equal(load_checkpoint(str(path)).state["x"], torch.ones(2))


def test_the_decoder_checks_in_r15s_order() -> None:
    good = checkpoint({"x": torch.arange(4.0)})
    load_checkpoint(good)
    # 2. too short, or too short for its header
    refused("CHECKPOINT_TRUNCATED", good[:51])
    longer = bytearray(good)
    longer[12:20] = struct.pack("<Q", len(good))
    refused("CHECKPOINT_TRUNCATED", bytes(longer))
    refused("CHECKPOINT_TRUNCATED", b"XXXXXXXX" + good[8:51])  # before the magic
    # 3. the magic, before the version and the sha256
    bad = bytearray(good)
    bad[:8] = b"COSMIQCX"
    bad[8:10] = struct.pack("<H", 9)
    refused("CHECKPOINT_MAGIC", bytes(bad))
    # 4. the version and reserved bytes, before the sha256
    for offset, value in ((8, 2), (10, 1)):
        bad = bytearray(good)
        bad[offset : offset + 2] = struct.pack("<H", value)
        refused("CHECKPOINT_VERSION", bytes(bad))
    # 5. the sha256, before the header
    bad = bytearray(good)
    bad[25] ^= 0xFF
    refused("CHECKPOINT_SHA256", bytes(bad))
    # 7. the size against blob_bytes, after the header
    doc, blob = split(good)
    doc["blob_bytes"] += 64
    refused("CHECKPOINT_TRUNCATED", craft(doc, blob))
    doc["format"] = "other"  # the header (6) comes first
    refused("CHECKPOINT_HEADER", craft(doc, blob))


def edit(path: list[Any], value: object) -> tuple[dict[str, Any], bytes]:
    """The header of a small checkpoint with the value at `path` replaced."""
    state: dict[str, object] = {
        "t": torch.ones(2, dtype=torch.float64, requires_grad=True),
        "g": torch.Generator().manual_seed(1),
        "n": np.random.Generator(np.random.PCG64(1)),
    }
    doc, blob = split(checkpoint(state))
    here: Any = doc
    for key in path[:-1]:
        here = here[key]
    here[path[-1]] = value
    return doc, blob


TENSOR = ["state", "$dict", 0, 1, "$tensor"]
GENERATOR = ["state", "$dict", 1, 1, "$torch_generator"]
NP_GENERATOR = ["state", "$dict", 2, 1, "$np_generator"]
HEADER_EDITS: list[tuple[list[Any], object]] = [
    (["format"], "cosmiq.checkpoint/2"),
    (["step"], -1),
    (["cosmiq"], 1),
    (["deterministic"], {"algorithms": False}),
    (["unverified"], True),
    (["state"], {"$tuple": []}),
    (["state", "$dict", 0, 0], 5),
    (["state", "$dict", 0], ["t"]),
    (["state", "$dict"], "pairs"),
    (["state", "$dict", 1, 0], "t"),
    (["state", "$dict", 0, 1], {"$set": [1]}),
    (["state", "$dict", 0, 1], {"$int": "5", "$f64": "0"}),
    (["state", "$dict", 0, 1], {"$int": "12"}),
    (["state", "$dict", 0, 1], {"$int": "0" + str(2**60)}),
    (["state", "$dict", 0, 1], {"$f64": "3ff0000000000000"}),
    (["state", "$dict", 0, 1], {"$f64": "nan"}),
    (["state", "$dict", 0, 1], {"$tuple": "x"}),
    (["state", "$dict", 0, 1], {"$dict": [[{"$int": "1"}, 1]]}),
    (["state", "$dict", 0, 1], {"$dict": [[True, 1]]}),
    (["state", "$dict", 0, 1], {"$dict": [[1, 1], [1, 2]]}),
    ([*TENSOR, "dtype"], "uint16"),
    ([*TENSOR, "shape"], [-1]),
    ([*TENSOR, "requires_grad"], 1),
    ([*TENSOR, "dtype"], "int64"),  # an integer tensor can't require grad
    ([*GENERATOR, "device"], "cuda"),
    ([*GENERATOR, "state", "$tensor", "dtype"], "int8"),
    ([*NP_GENERATOR, "bit_generator"], "Other"),
    (["rng", "python", "$tuple", 0], 2),
    (["rng", "python", "$tuple", 1, "$tuple"], [1, 2]),
    (["rng", "numpy_legacy", "$tuple", 0], "PCG64"),
    (["rng", "torch_cpu"], None),
    (["rng", "torch_cuda"], [1]),
    (["rng"], {"python": None}),
    ([*TENSOR, "shape"], [1] * 33),  # past NumPy 1's 32 dimensions
    (["rng", "python", "$tuple", 1, "$tuple", -1], 625),  # an index past the 624 words
    (["rng", "python", "$tuple", 1, "$tuple", 0], 2**32),  # a word past 32 bits
    (["rng", "numpy_legacy", "$tuple", 2], 625),
    (["rng", "numpy_legacy", "$tuple", 3], 2),
    (["rng", "torch_cpu", "$tensor", "shape"], [64]),  # not torch's state length
]


@pytest.mark.parametrize(("path", "value"), HEADER_EDITS, ids=lambda x: repr(x)[:40])
def test_a_header_that_breaks_the_schema_is_refused(path: list[Any], value: object) -> None:
    refused("CHECKPOINT_HEADER", craft(*edit(path, value)))


@pytest.mark.parametrize(
    "text",
    [
        b"\xff\xfe",
        b"{not json",
        b'"x"',
        b"[]",
        b'{"format": NaN}',
        b'{"format": 1e400}',
        b'{"format": 9007199254740993}',
        b'{"format": 123456789012345678901234567890}',  # refused by its length (m17)
        b'{"format": 1, "format": 2}',
    ],
)
def test_a_header_that_isnt_one_is_refused(text: bytes) -> None:
    refused("CHECKPOINT_HEADER", craft(text))


def test_unterminated_strings_are_refused_in_linear_time() -> None:
    # A regex that strips strings costs O(n²) on these (code audit M1); the parser is linear.
    for text in (b'"' + b'\\"' * (512 * 1024), b'\\"' * (512 * 1024)):
        began = time.perf_counter()
        refused("CHECKPOINT_HEADER", craft(text))
        assert time.perf_counter() - began < 1.0


def long_key_over_a_long_list(scale: float) -> bytes:
    """Code audit M4's file: a valid checkpoint whose state is one key of `scale` MiB over a list
    of `scale` times 524,288 zeros."""
    doc, blob = split(checkpoint({"a": [0]}))
    doc["state"] = {"$dict": [["k" * round(scale * (1 << 20)), [0] * round(scale * 524_288)]]}
    return craft(doc, blob)


@contextmanager
def untraced() -> Iterator[None]:
    """Time the decoder, not the tracer: check_all's branch coverage makes these pure-Python
    loops about 4.5 times slower (measured on the gate box, under the same load: 0.73 s a load
    plain, 3.3 s traced). Without coverage, it does nothing."""
    measuring = coverage.Coverage.current()
    if measuring is None:
        yield
        return
    measuring.stop()
    try:
        yield
    finally:
        measuring.start()


def timed_load(data: bytes) -> float:
    """The process's CPU seconds for one load (time.process_time), not wall time: on a loaded
    shared host, wall time broke the 6x rule twice (8.1a's gate, and 8.6's: 6.69), from time
    the process spent waiting (8.6 code audit M1, principle 11). The thresholds are unchanged.

    With the cyclic garbage collector off, as `timeit` times: a full collection walks every
    object the whole test process holds, so its cost is the session's, not this file's, and it
    comes every so many allocations, so the 4-MiB loads can't escape it as the least of five
    1-MiB loads can. On CI's Python 3.11 it broke the 6x rule (6.17): the 1-MiB loads split
    0.14 s / 0.37 s and the 4-MiB 0.85 s / 1.11 s, the same 0.24 s step. Reference counting
    still frees what each load drops."""
    gc.collect()
    was_on = gc.isenabled()
    gc.disable()
    try:
        began = time.process_time()
        load_checkpoint(data)
        return time.process_time() - began
    finally:
        if was_on:
            gc.enable()


def timed_rounds(files: list[bytes], rounds: int = 5) -> list[list[float]]:
    """Each file's CPU times (`timed_load`), loaded in turn: round after round, every file once,
    so each file's least time is taken over the same stretch of the host's load (they were
    timed file by file: five ¼-MiB loads, then five 4-MiB)."""
    times: list[list[float]] = [[] for _ in files]
    for _ in range(rounds):
        for timed, data in zip(times, files, strict=True):
            timed.append(timed_load(data))
    return times


LINEAR = 64
"""M4's rule (c) over a 16-times span: the 4-MiB file loads in at most 64 times the ¼-MiB
file's time (the least of 5 CPU times each, `timed_rounds`). Linear is 16 times, quadratic
256; 64 is half-way between them on a log scale."""


def linear(times: list[list[float]]) -> None:
    """The 4-MiB file's least time is at most LINEAR times the ¼-MiB file's.

    Rule (a) was an absolute "the 1-MiB file loads in under 2.0 s, each of 5 times". That bound
    is the host's, not the decoder's: beside 7 xdist workers the gate boxes measured 1.95-2.09
    s a load (0.2.0 base and agent 3 boxes, 8 Dec), and 0.73 s alone. So since 0.2.0 it was
    restated as linear scaling, 6 times at most from each file to the next of ¼, 1 and 4 MiB.

    That broke on linear loads too, under the full suite on 8 vCPUs (Rust core steps 3 and 4: 3
    of 6 runs, 6.0 to 7.7). On a loaded host every size ran several times slower than alone,
    and unevenly: five ¼-MiB loads spread over 2.2 times (0.36 to 0.81 s, 0.09 s alone), five
    4-MiB loads within 9% (10.3 to 11.2 s, 1.44 s alone). Under a load that comes and goes, the
    least of 5 short loads finds a quieter moment than a long load can, which a 4-times step
    can't absorb under a 6-times bound. Over the 16-times span those runs measured 28 to 34
    times, under 64, while a quadratic decoder still takes 4 times more than 64."""
    small, large = (min(t) for t in times)
    assert large <= LINEAR * small, times


def test_a_long_key_over_a_long_list_loads_in_linear_time() -> None:
    """M4's rules (a) and (c), fixed before the fix, restated as linear scaling (`linear`): the
    4-MiB file loads (or is refused by name) in at most 64 times the ¼-MiB file's time, 16 times
    its size. CPU time, the least of 5 (8.6 code audit M1; was 3)."""
    files = {scale: long_key_over_a_long_list(scale) for scale in (0.25, 1, 4)}
    loaded = load_checkpoint(files[1])  # untimed, under coverage if it's on
    assert len(loaded.state["k" * (1 << 20)]) == 524_288
    with untraced():
        times = timed_rounds([files[0.25], files[4]])
    linear(times)


def long_key_over_containers(scale: float, kind: str) -> bytes:
    """7a code audit m24's files: one key of `scale` MiB over items that are containers, so the
    path branches run for every item: `scale` x 131,072 empty lists, or a `$dict` of `scale` x
    65,536 pairs (fewer: a pair is longer, and the 4-MiB file must stay under 32 MiB)."""
    doc, blob = split(checkpoint({"a": [0]}))
    if kind == "lists":
        items: object = [[] for _ in range(round(scale * 131_072))]
    else:
        items = {"$dict": [[f"k{i}", 0] for i in range(round(scale * 65_536))]}
    doc["state"] = {"$dict": [["k" * round(scale * (1 << 20)), items]]}
    return craft(doc, blob)


@pytest.mark.parametrize("kind", ["lists", "pairs"])
def test_a_long_key_over_containers_loads_in_linear_time(kind: str) -> None:
    """m24: M4's rules (a) and (c) on items that are containers (a list of lists, a `$dict` of
    pairs), restated as linear scaling (`linear`): the 4-MiB file loads in at most 64 times the
    ¼-MiB file's least time. CPU time, the least of 5 (8.6 audit M1)."""
    files = {scale: long_key_over_containers(scale, kind) for scale in (0.25, 1, 4)}
    loaded = load_checkpoint(files[1])  # untimed, under coverage if it's on
    assert len(loaded.state["k" * (1 << 20)]) == (131_072 if kind == "lists" else 65_536)
    with untraced():
        times = timed_rounds([files[0.25], files[4]])
    linear(times)


def test_a_leaf_that_doesnt_decode_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    good = checkpoint({"x": torch.ones(2)})

    def broken(self: object, name: str, body: dict[str, Any]) -> object:
        raise ValueError("a shape NumPy refuses")

    monkeypatch.setattr(ck._Builder, "array", broken)
    refused("CHECKPOINT_HEADER", good)


def test_too_many_dimensions_are_refused_writing() -> None:
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":  # NumPy 1 makes no array past 32
        with pytest.raises(RefusedError, match="CHECKPOINT_TYPE"):
            checkpoint({"a": [np.zeros([1] * 33)]})
    with pytest.raises(RefusedError, match="CHECKPOINT_TYPE"):
        checkpoint({"t": [torch.zeros([1] * 33)]})


def test_a_generator_state_that_doesnt_load_is_refused() -> None:
    doc, blob = edit([*NP_GENERATOR, "bit_generator"], "MT19937")
    refused("CHECKPOINT_HEADER", craft(doc, blob))
    doc, blob = edit([*NP_GENERATOR, "state", "$dict", 1, 1, "$dict", 0, 1], {"$int": str(2**200)})
    refused("CHECKPOINT_HEADER", craft(doc, blob))  # an OverflowError inside numpy
    doc, blob = split(checkpoint({"g": torch.Generator()}))
    body = doc["state"]["$dict"][0][1]["$torch_generator"]["state"]["$tensor"]
    body["shape"], body["nbytes"] = [64], 64
    refused("CHECKPOINT_HEADER", craft(doc, blob))


def test_leaves_must_sit_inside_the_blob_aligned_and_apart() -> None:
    state: dict[str, object] = {"a": torch.arange(4.0), "b": np.arange(4.0)}
    doc, blob = split(checkpoint(state))
    outside = -(-doc["blob_bytes"] // 64) * 64
    changes: list[tuple[int, str, str, int]] = [
        (0, "$tensor", "offset", 8),  # not 64-aligned
        (0, "$tensor", "offset", outside),  # past the blob
        (0, "$tensor", "nbytes", 8),  # not 4 float32s
        (1, "$ndarray", "offset", 0),  # on top of "a"
    ]
    for index, tag, key, value in changes:
        broken = copy.deepcopy(doc)
        broken["state"]["$dict"][index][1][tag][key] = value
        refused("CHECKPOINT_LEAF", craft(broken, blob))


def test_the_runtime_holds_no_pickle() -> None:
    banned_modules = {"pickle", "cloudpickle", "dill", "marshal", "shelve", "_pickle"}
    found: list[tuple[str, str]] = []
    for path in sorted(RUNTIME.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found += [
                    (path.name, a.name)
                    for a in node.names
                    if a.name.split(".")[0] in banned_modules
                ]
            elif (
                isinstance(node, ast.ImportFrom)
                and (node.module or "").split(".")[0] in banned_modules
            ):
                found.append((path.name, str(node.module)))
            elif isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                if name in ("eval", "exec", "torch.load", "torch.save", "__import__"):
                    found.append((path.name, name))
                if name in ("np.load", "numpy.load") and any(
                    k.arg == "allow_pickle" for k in node.keywords
                ):
                    found.append((path.name, name))
    assert found == []
    assert len(list(RUNTIME.glob("*.py"))) >= 10


def test_only_the_env_module_reads_the_bypass_count() -> None:
    readers = sorted(
        path.name
        for path in RUNTIME.glob("*.py")
        if "unverified_bypass_count(" in path.read_text(encoding="utf-8")
        or "import unverified_bypass_count" in path.read_text(encoding="utf-8")
    )
    assert readers == ["_env.py"]


def test_a_bypass_count_marks_the_header_unverified() -> None:
    loaded = load_checkpoint(checkpoint({}, bypasses=2))
    assert loaded.header["unverified"] is True
    assert loaded.header["unverified_bypass_count"] == 2
