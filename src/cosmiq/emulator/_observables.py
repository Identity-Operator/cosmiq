"""The observables (WP6, agent B; plan §5): diagonal in the g/r basis, which is all an analog
device measures.

Each is reduced from the engine's state in float64, one trajectory at a time, with the
readout map (T3) and empty sites (T0) applied exactly; the emulator then averages over the
trajectories.

- `density()`: ⟨nᵢ⟩, [B, N]. An empty site is left out, E[nᵢ·preᵢ]/E[preᵢ], as in
  `Shots.rydberg_density`. Lost atoms are left out too, which changes nothing: loss at readout
  doesn't depend on the outcome.
- `correlation()`: ⟨nᵢnⱼ⟩, [B, N, N], with ⟨nᵢ⟩ on the diagonal; empty sites are left out
  pair by pair.
- `probabilities()`: the distribution of read bitstrings, [B, 2^N], in
  `CONVENTIONS.state_order`. An empty site holds no Rydberg atom, so it reads as g.
- `projector(bitstrings)`: the probability of reading any of these bitstrings, [B].
- `diagonal(weights_or_fn, name=)`: Σ_b w_b·P(b), [B].
"""

import functools
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, ClassVar

import numpy as np
import torch

from cosmiq._errors import FormatError, refuse
from cosmiq.emulator import _rust_obs
from cosmiq.emulator._noise import Value

LARGE_BYTES = 2 * 2**30
"""A [B, 2^N] float64 array above this many bytes is refused unless allow_large=True."""

_BLOCK = 2**22
"""Elements of the [R, block, N] product built at once for correlations."""

KEEP_BITS_BYTES = 256 << 20
"""With a gradient, `density()`'s and `correlation()`'s bit blocks are kept for the backward
pass when their whole table, 8·N·2^N bytes, is at most this (up to 20 atoms: 160 MiB at 20),
so the backward doesn't make them again; above it they're made again, block by block, which is
what lets 27 atoms fit (plan v0.1.1 §2). Each such observable then holds one table until its
backward (`kept_bits_bytes`, counted by the emulator's memory check)."""

Evaluate = Callable[["Readout"], tuple[torch.Tensor, torch.Tensor | None]]
"""A bound observable: per-trajectory numerators and weights (None: weight 1)."""


class Readout:
    """One chunk of trajectories, as the observables read them: |ψ|² in float64 [R, D],
    which sites are filled ([R, N], None: all), and the readout errors ε and ε'."""

    def __init__(
        self,
        probabilities: torch.Tensor,
        n_atoms: int,
        present: torch.Tensor | None = None,
        false_positive: Value = 0.0,
        false_negative: Value = 0.0,
        keep_bits: bool = True,
        native: bool = False,
    ) -> None:
        self.probabilities = probabilities
        self.n_atoms = n_atoms
        self.present = present
        self.false_positive = false_positive
        self.false_negative = false_negative
        self.keep_bits = keep_bits
        """Whether a gradient's bit blocks may be kept for the backward pass, under
        `KEEP_BITS_BYTES`: False where the graph outlives the chunk (a checkpointed run keeps
        every chunk's graph until the backward)."""
        self.native = native and _rust_obs.fits(probabilities)
        """Whether the sums over the basis run on the engine (`_rust_obs`): for a chunk the
        engine evolved, float64 on the CPU, so its readout doesn't depend on the thread count.
        Other runs keep 0.1.0's arithmetic (`_reduce`)."""

    @property
    def maps(self) -> bool:
        """True when the readout map isn't the identity."""
        return _nonzero(self.false_positive) or _nonzero(self.false_negative)

    @functools.cached_property
    def raw_density(self) -> torch.Tensor:
        """[R, N]: P(atom i in r), before the readout map."""
        if self.native:
            return _rust_obs.sums(self._contiguous(), self.n_atoms, pairs=False)
        return _reduce(self._contiguous(), self.n_atoms, pairs=False, keep=self.keep_bits)

    @functools.cached_property
    def raw_pairs(self) -> torch.Tensor:
        """[R, N, N]: P(atoms i and j both in r), before the readout map."""
        if self.native:
            return _rust_obs.sums(self._contiguous(), self.n_atoms, pairs=True)
        return _reduce(self._contiguous(), self.n_atoms, pairs=True, keep=self.keep_bits)

    def weighted(self, weights: torch.Tensor) -> torch.Tensor:
        """[R]: the read distribution's sum against `weights` [D] (a diagonal's readout), on
        the engine when this readout is native, the weights float64 and constant."""
        mapped = self.mapped
        if (
            self.native
            and _rust_obs.fits(mapped)
            and weights.dtype == torch.float64
            and not weights.requires_grad
        ):
            return _rust_obs.dot(mapped, weights)
        return mapped @ weights

    def _contiguous(self) -> torch.Tensor:
        """|ψ|², which must be contiguous: each block is a slice of it, and 0.1.0's numbers
        came from the slices of a contiguous array (`_squared` and `_density.populations` make
        one). A copy here could change which kernels run, so it's refused, not copied."""
        if not self.probabilities.is_contiguous():
            raise RuntimeError("internal: the readout's probabilities aren't contiguous")
        return self.probabilities

    @functools.cached_property
    def density(self) -> torch.Tensor:
        """[R, N]: ⟨nᵢ⟩ as read: ε + (1 - ε - ε')⟨nᵢ⟩."""
        if not self.maps:
            return self.raw_density
        eps, eps2 = self.false_positive, self.false_negative
        return eps + (1.0 - eps - eps2) * self.raw_density

    @functools.cached_property
    def pairs(self) -> torch.Tensor:
        """[R, N, N]: ⟨nᵢnⱼ⟩ as read, the flips independent per site: for i ≠ j,
        ε² + ε(1 - ε - ε')(⟨nᵢ⟩ + ⟨nⱼ⟩) + (1 - ε - ε')²⟨nᵢnⱼ⟩, and ⟨nᵢ⟩ (as read) on the
        diagonal, since a read label squared is itself."""
        if not self.maps:
            return self.raw_pairs
        eps, eps2 = self.false_positive, self.false_negative
        keep = 1.0 - eps - eps2
        n = self.raw_density
        off = (
            eps * eps + eps * keep * (n[:, :, None] + n[:, None, :]) + keep * keep * self.raw_pairs
        )
        eye = torch.eye(self.n_atoms, dtype=torch.bool, device=n.device)
        return torch.where(eye, torch.diag_embed(self.density), off)

    @functools.cached_property
    def mapped(self) -> torch.Tensor:
        """[R, D]: the read distribution, the 2-by-2 map applied on every filled site (an empty
        site reads as g, so it isn't flipped)."""
        p = self.probabilities
        if not self.maps:
            return p
        rows, n = p.shape[0], self.n_atoms
        ones = p.new_ones(rows, n)
        filled = ones if self.present is None else self.present
        eps_all = self.false_positive * filled
        eps2_all = self.false_negative * filled
        for i in range(n):
            q = p.reshape(rows, 2**i, 2, 2 ** (n - 1 - i))
            g, r = q[:, :, 0, :], q[:, :, 1, :]
            eps = eps_all[:, i, None, None]
            eps2 = eps2_all[:, i, None, None]
            read_g = (1.0 - eps) * g + eps2 * r
            read_r = eps * g + (1.0 - eps2) * r
            p = torch.stack([read_g, read_r], 2).reshape(rows, -1)
        return p


class Observable:
    """A diagonal observable. Build one with `density()`, `correlation()`,
    `probabilities()`, `projector(...)` or `diagonal(...)`; `name` keys the result's
    `expectations`."""

    _full: ClassVar[bool] = False
    """True when it reads the whole read distribution (a [B, 2^N] array per chunk)."""

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise FormatError(f"an observable's name is a non-empty string, not {name!r}")
        self.name = name

    def shape(self, n_atoms: int) -> tuple[int, ...]:
        """The shape of one batch row's value."""
        raise NotImplementedError

    def bind(self, n_atoms: int, batch: int, device: torch.device) -> Evaluate:
        """Checks the observable against a register of `n_atoms` (FormatError) and returns
        its per-trajectory evaluation."""
        raise NotImplementedError

    def _weighted(self, present: bool) -> bool:
        """True when its trajectories carry weights (empty sites left out)."""
        return False

    def _reads_bits(self) -> bool:
        """True when it's reduced over the bit blocks (`Readout.raw_density`, `raw_pairs`)."""
        return False

    def _table_bytes(self, n_atoms: int) -> int:
        """Bytes its evaluation builds once, before the first chunk (`prepare`)."""
        return 0

    def _held_bytes(self, n_atoms: int) -> int:
        """Bytes its evaluation holds through the run (on the run's device)."""
        return 0

    def __repr__(self) -> str:
        return f"{type(self).__name__.lstrip('_')}(name={self.name!r})"


class _Density(Observable):
    def shape(self, n_atoms: int) -> tuple[int, ...]:
        return (n_atoms,)

    def _weighted(self, present: bool) -> bool:
        return present

    def _reads_bits(self) -> bool:
        return True

    def bind(self, n_atoms: int, batch: int, device: torch.device) -> Evaluate:
        def evaluate(readout: Readout) -> tuple[torch.Tensor, torch.Tensor | None]:
            if readout.present is None:
                return readout.density, None
            return readout.density * readout.present, readout.present

        return evaluate


class _Correlation(Observable):
    def shape(self, n_atoms: int) -> tuple[int, ...]:
        return (n_atoms, n_atoms)

    def _weighted(self, present: bool) -> bool:
        return present

    def _reads_bits(self) -> bool:
        return True

    def bind(self, n_atoms: int, batch: int, device: torch.device) -> Evaluate:
        def evaluate(readout: Readout) -> tuple[torch.Tensor, torch.Tensor | None]:
            if readout.present is None:
                return readout.pairs, None
            both = readout.present[:, :, None] * readout.present[:, None, :]
            return readout.pairs * both, both

        return evaluate


class _Probabilities(Observable):
    _full = True

    def __init__(self, name: str, allow_large: bool) -> None:
        super().__init__(name)
        if not isinstance(allow_large, bool):
            raise FormatError(f"allow_large must be True or False, not {allow_large!r}")
        self.allow_large = allow_large

    def shape(self, n_atoms: int) -> tuple[int, ...]:
        return (2**n_atoms,)

    def bind(self, n_atoms: int, batch: int, device: torch.device) -> Evaluate:
        refuse_large(batch, n_atoms, self.allow_large)
        return lambda readout: (readout.mapped, None)


class _Projector(Observable):
    _full = True

    def __init__(self, name: str, bitstrings: Sequence[str | Sequence[int]]) -> None:
        super().__init__(name)
        if isinstance(bitstrings, str):
            bitstrings = [bitstrings]
        if not isinstance(bitstrings, Iterable):
            raise FormatError(
                f'projector() takes a bitstring or a list of them (atom 0 first: "0110"), '
                f"not {type(bitstrings).__name__}"
            )
        self.bitstrings = tuple(_bits_of(b) for b in bitstrings)
        if not self.bitstrings:
            raise FormatError("projector() needs at least one bitstring")

    def shape(self, n_atoms: int) -> tuple[int, ...]:
        return ()

    def bind(self, n_atoms: int, batch: int, device: torch.device) -> Evaluate:
        indices = sorted({_index(bits, n_atoms) for bits in self.bitstrings})
        chosen = torch.tensor(indices, dtype=torch.int64, device=device)
        return lambda readout: (readout.mapped.index_select(1, chosen).sum(1), None)


class _Diagonal(Observable):
    _full = True

    def __init__(self, name: str, weights: Any) -> None:
        super().__init__(name)
        if not callable(weights):
            weights = _weights_tensor(weights, None)
        self.weights = weights

    def shape(self, n_atoms: int) -> tuple[int, ...]:
        return ()

    def _table_bytes(self, n_atoms: int) -> int:
        # A function of the bits: the int64 [2^N, N] table, its index, and the function's
        # output, taken as [2^N] float64 (plan v0.1.1 M3). The kept float64 weights are
        # `_held_bytes`, counted with what the run holds.
        if not callable(self.weights):
            return 0
        size = 1 << n_atoms
        return 8 * size * n_atoms + 2 * 8 * size

    def _held_bytes(self, n_atoms: int) -> int:
        return 8 << n_atoms  # the [2^N] float64 weights on the run's device

    def bind(self, n_atoms: int, batch: int, device: torch.device) -> Evaluate:
        if callable(self.weights):
            return _FunctionWeights(self.weights, n_atoms, device)
        weights = _weights_tensor(self.weights, 2**n_atoms).to(device)
        return lambda readout: (readout.weighted(weights), None)


class _FunctionWeights:
    """A diagonal given as a function of the bits, bound: `prepare` builds the [2^N, N] table,
    calls the function once with it and keeps the [2^N] weights. The emulator calls `prepare`
    after its memory check has counted the table (`Observable._table_bytes`; plan v0.1.1 M4);
    the first evaluation calls it otherwise."""

    def __init__(self, fn: Callable[[torch.Tensor], Any], n_atoms: int, device: torch.device):
        self.fn = fn
        self.n_atoms = n_atoms
        self.device = device
        self.weights: torch.Tensor | None = None

    def prepare(self) -> torch.Tensor:
        if self.weights is None:
            size, n = 2**self.n_atoms, self.n_atoms
            index = torch.arange(size, dtype=torch.int64, device=self.device)
            shifts = torch.arange(n - 1, -1, -1, dtype=torch.int64, device=self.device)
            bits = index[:, None] >> shifts
            del index
            bits &= 1  # in place: 0.1.0's `(index[:, None] >> shifts) & 1`, one table held
            weights = _weights_tensor(self.fn(bits), size)
            del bits
            self.weights = weights.to(self.device)
        return self.weights

    def __call__(self, readout: Readout) -> tuple[torch.Tensor, torch.Tensor | None]:
        return readout.weighted(self.prepare()), None


def prepare(evaluate: Evaluate) -> None:
    """Runs what a bound observable builds once (a diagonal's function of the bits)."""
    if isinstance(evaluate, _FunctionWeights):
        evaluate.prepare()


def density() -> Observable:
    r""":math:`\langle n_i \rangle` per atom, [B, N], empty sites left out
    (:math:`E[n_i \cdot \mathrm{pre}_i]/E[\mathrm{pre}_i]`)."""
    return _Density("density")


def correlation() -> Observable:
    r""":math:`\langle n_i n_j \rangle`, [B, N, N], with :math:`\langle n_i \rangle` on the
    diagonal; empty sites left out pair by pair."""
    return _Correlation("correlation")


def probabilities(*, allow_large: bool = False) -> Observable:
    r"""The read bitstring distribution, :math:`[B, 2^N]` float64 in `CONVENTIONS.state_order`
    (atom 0 the most significant bit). Refused above 2 GiB unless `allow_large=True`."""
    return _Probabilities("probabilities", allow_large)


def projector(
    bitstrings: Sequence[str | Sequence[int]] | str, *, name: str = "projector"
) -> Observable:
    """The probability of reading any of `bitstrings`, [B]. A bitstring is atom 0 first:
    "0110", "grrg", or [0, 1, 1, 0]."""
    return _Projector(name, bitstrings)


def diagonal(weights_or_fn: Any, *, name: str = "diagonal") -> Observable:
    r""":math:`\sum_b w_b P(b)`, [B]: `weights_or_fn` is a :math:`[2^N]` weight vector (array or
    tensor, which may require grad), or a function of the bits, `fn(bits) -> [2^N]`, where
    `bits` is a :math:`[2^N, N]` int64 tensor (row :math:`b` is basis state :math:`b`, atom 0
    first). The function is called once per run, after the memory check, which counts that
    table (:math:`8 \cdot N \cdot 2^N` bytes) and refuses the run when it doesn't fit. What the
    function builds for itself (for example `(bits * w).sum(1)`'s product, another table) isn't
    counted."""
    return _Diagonal(name, weights_or_fn)


def refuse_large(batch: int, n_atoms: int, allow_large: bool) -> None:
    """MemoryError when [batch, 2^n_atoms] float64 is above LARGE_BYTES and not allowed."""
    size = batch * 2**n_atoms * 8
    if size > LARGE_BYTES and not allow_large:
        gib, limit = size / 2**30, LARGE_BYTES // 2**30
        refuse("PROBS_LARGE", batch=batch, atoms=n_atoms, gib=gib, limit=limit)


def _nonzero(value: Value) -> bool:
    if isinstance(value, torch.Tensor):
        return value.requires_grad or bool(value.detach() != 0)
    return value != 0


def _bit_blocks(
    n_atoms: int, device: torch.device, width: int
) -> Iterator[tuple[int, torch.Tensor]]:
    """(start, bits) over the basis, bits [block, N] float64, block chosen so that a
    [width, block, N] product stays near _BLOCK elements. Each block is made when it's asked
    for, so only the one in use is held (0.1.0 built them all first: 2^N·N float64)."""
    size = 2**n_atoms
    block = max(1, min(size, _BLOCK // max(1, width * n_atoms)))
    shifts = torch.arange(n_atoms - 1, -1, -1, dtype=torch.int64, device=device)
    for start in range(0, size, block):
        yield start, _bits(start, min(size, start + block), shifts)


def _bits(start: int, stop: int, shifts: torch.Tensor) -> torch.Tensor:
    """[stop - start, N] float64: row b is basis state start + b, atom 0 first: 0.1.0's
    `((index[:, None] >> shifts) & 1).to(float64)`, with the mask applied in place, so one
    int64 block is its only temporary (`block_bytes`)."""
    index = torch.arange(start, stop, dtype=torch.int64, device=shifts.device)
    table = index[:, None] >> shifts
    del index
    table &= 1
    return table.to(torch.float64)


def kept_bits_bytes(n_atoms: int) -> int:
    """The bytes one of `density()` and `correlation()` keeps through a gradient run: its whole
    float64 bit table when that's at most `KEEP_BITS_BYTES`, otherwise none."""
    table = 8 * n_atoms << n_atoms
    return table if table <= KEEP_BITS_BYTES else 0


def block_bytes(n_atoms: int, rows: int) -> int:
    """The most bytes the readout's bit blocks hold at once beyond its [rows, 2^N] arrays,
    forward or backward: two blocks of at most `_BLOCK` entries (the bits and their int64
    temporary; for correlations, the [rows, block, N] product and, in the backward pass, its
    gradient) and the block's int64 index."""
    size = 1 << n_atoms
    return 2 * 8 * min(_BLOCK, rows * size * n_atoms) + 8 * min(size, _BLOCK)


def _term(p: torch.Tensor, bits: torch.Tensor, pairs: bool) -> torch.Tensor:
    """One block's share, 0.1.0's expressions: p [R, block] @ bits, or Σ_b p·bᵢ·bⱼ."""
    if pairs:
        return (p[:, :, None] * bits).transpose(1, 2) @ bits
    return p @ bits


def _width(rows: int, n_atoms: int, pairs: bool) -> int:
    return rows * n_atoms if pairs else 1


def _reduce(p: torch.Tensor, n_atoms: int, *, pairs: bool, keep: bool = False) -> torch.Tensor:
    """`_Reduce` on p, tracked (as 0.1.0's blocks were) when autograd records this call; with
    `keep`, its bit blocks are kept for the backward pass when the table is small enough
    (`kept_bits_bytes`)."""
    tracked = torch.is_grad_enabled() and p.requires_grad
    keep = keep and tracked and kept_bits_bytes(n_atoms) > 0
    out: torch.Tensor = _Reduce.apply(p, n_atoms, pairs, tracked, keep)  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
    return out


class _Reduce(torch.autograd.Function):
    """p [R, 2^N] -> the raw densities [R, N] (`pairs` False) or pairs [R, N, N], over the
    bit blocks (plan v0.1.1 §2, `_BitReduce`): 0.1.0's arithmetic (the same blocks, the same
    expression per block, summed in the same order), but each block is made, used and freed,
    and no tensor is saved for the backward pass, which makes the blocks again (`_Transposed`).
    With `keep` (a table of at most `KEEP_BITS_BYTES`), the blocks are kept on `ctx` instead,
    as constants, and the backward reuses them: the same tensors, so the same numbers.

    The forward and the backward run each block's expression as 0.1.0 did under autograd
    (a leaf that requires grad, and `torch.autograd.grad` for the block's share of p's
    gradient), so torch picks the same kernels and the numbers are 0.1.0's, bit for bit
    (tests/emulator/test_observables.py checks it against 0.1.0's code). Both directions
    are linear maps with constant bits, each the other's transpose, so each one's backward
    is the other: gradients of any order."""

    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any, p: torch.Tensor, n_atoms: int, pairs: bool, tracked: bool, keep: bool
    ) -> torch.Tensor:
        ctx.n_atoms, ctx.pairs = n_atoms, pairs
        kept: list[tuple[int, torch.Tensor]] | None = [] if keep else None
        rows = p.shape[0]
        total = p.new_zeros((rows, n_atoms, n_atoms) if pairs else (rows, n_atoms))
        for start, bits in _bit_blocks(n_atoms, p.device, _width(rows, n_atoms, pairs)):
            block = p[:, start : start + len(bits)]
            if tracked:  # as 0.1.0 ran it under a gradient: matmul's dispatch may differ
                with torch.enable_grad():
                    term = _term(block.detach().requires_grad_(), bits, pairs).detach()
            else:
                term = _term(block, bits, pairs)
            total = total + term
            if kept is not None:
                kept.append((start, bits))
            del bits, block, term
        ctx.blocks = kept
        return total

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:  # type: ignore[override,unused-ignore]
        blocks, ctx.blocks = ctx.blocks, None  # freed once used; a second backward remakes them
        transposed: torch.Tensor = _Transposed.apply(grad, ctx.n_atoms, ctx.pairs, blocks)  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
        return transposed, None, None, None, None


class _Transposed(torch.autograd.Function):
    """`_Reduce`'s transpose: a cotangent of its output -> the cotangent of p, [R, 2^N],
    block by block into one buffer (0.1.0 summed a full [R, 2^N] per block). `blocks` are
    the forward's kept bit blocks, or None to make them again."""

    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any,
        grad: torch.Tensor,
        n_atoms: int,
        pairs: bool,
        blocks: list[tuple[int, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        ctx.n_atoms, ctx.pairs = n_atoms, pairs
        rows = grad.shape[0]
        out = grad.new_zeros(rows, 2**n_atoms)
        source: Iterable[tuple[int, torch.Tensor]] = (
            blocks
            if blocks is not None
            else _bit_blocks(n_atoms, grad.device, _width(rows, n_atoms, pairs))
        )
        for start, bits in source:
            stop = start + len(bits)
            # 0.1.0's slice of p: its shape and strides (the values don't enter a linear map's
            # gradient).
            leaf = out[:, start:stop].detach().requires_grad_()
            with torch.enable_grad():
                (piece,) = torch.autograd.grad(_term(leaf, bits, pairs), leaf, grad.detach())
            out[:, start:stop] = piece
            del bits, leaf, piece
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:  # type: ignore[override,unused-ignore]
        return _reduce(grad, ctx.n_atoms, pairs=ctx.pairs), None, None, None


def _bits_of(bitstring: Any) -> tuple[int, ...]:
    if isinstance(bitstring, str):
        table = {"0": 0, "1": 1, "g": 0, "r": 1}
        if not bitstring or any(c not in table for c in bitstring):
            raise FormatError(
                f"a bitstring is written with 0/1 or g/r, atom 0 first, not {bitstring!r}"
            )
        return tuple(table[c] for c in bitstring)
    try:
        bits = tuple(int(b) for b in bitstring)
    except (TypeError, ValueError):
        raise FormatError(
            f"a bitstring is a string or a sequence of 0/1, not {bitstring!r}"
        ) from None
    if not bits or any(b not in (0, 1) for b in bits):
        raise FormatError(f"a bitstring holds only 0 and 1, not {bitstring!r}")
    return bits


def _index(bits: tuple[int, ...], n_atoms: int) -> int:
    if len(bits) != n_atoms:
        shown = "".join(map(str, bits))
        raise FormatError(f"the bitstring {shown!r} has {len(bits)} bits for {n_atoms} atoms")
    return int("".join(map(str, bits)), 2)


def _weights_tensor(weights: Any, size: int | None) -> torch.Tensor:
    if isinstance(weights, torch.Tensor):
        if weights.is_complex():
            raise FormatError("diagonal weights must be real")
        tensor = weights.to(torch.float64)
    else:
        try:
            complex_ = bool(np.iscomplexobj(weights))
        except (TypeError, ValueError):  # ragged, or not numbers: the conversion says so
            complex_ = False
        if complex_:
            raise FormatError("diagonal weights must be real")
        try:
            tensor = torch.from_numpy(np.array(weights, dtype=np.float64))
        except (TypeError, ValueError):
            raise FormatError(
                f"diagonal weights must be one vector of numbers, not this {type(weights).__name__}"
            ) from None
    if tensor.dim() != 1:
        raise FormatError(f"diagonal weights must be one vector, got shape {tuple(tensor.shape)}")
    if size is not None and len(tensor) != size:
        raise FormatError(f"diagonal weights need {size} entries (2^N), got {len(tensor)}")
    if not bool(torch.isfinite(tensor.detach()).all()):
        raise FormatError("diagonal weights must be finite")
    return tensor
