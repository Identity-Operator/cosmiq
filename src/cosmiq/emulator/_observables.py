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
from collections.abc import Callable, Iterable, Sequence
from typing import Any, ClassVar

import numpy as np
import torch

from cosmiq._errors import FormatError, refuse
from cosmiq.emulator._noise import Value

LARGE_BYTES = 2 * 2**30
"""A [B, 2^N] float64 array above this many bytes is refused unless allow_large=True."""

_BLOCK = 2**22
"""Elements of the [R, block, N] product built at once for correlations."""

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
    ) -> None:
        self.probabilities = probabilities
        self.n_atoms = n_atoms
        self.present = present
        self.false_positive = false_positive
        self.false_negative = false_negative

    @property
    def maps(self) -> bool:
        """True when the readout map isn't the identity."""
        return _nonzero(self.false_positive) or _nonzero(self.false_negative)

    @functools.cached_property
    def raw_density(self) -> torch.Tensor:
        """[R, N]: P(atom i in r), before the readout map."""
        total = self.probabilities.new_zeros(self.probabilities.shape[0], self.n_atoms)
        for start, bits in _bit_blocks(self.n_atoms, self.probabilities.device, 1):
            total = total + self.probabilities[:, start : start + len(bits)] @ bits
        return total

    @functools.cached_property
    def raw_pairs(self) -> torch.Tensor:
        """[R, N, N]: P(atoms i and j both in r), before the readout map."""
        rows, n = self.probabilities.shape[0], self.n_atoms
        total = self.probabilities.new_zeros(rows, n, n)
        for start, bits in _bit_blocks(n, self.probabilities.device, rows * n):
            p = self.probabilities[:, start : start + len(bits)]
            total = total + (p[:, :, None] * bits).transpose(1, 2) @ bits
        return total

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

    def __repr__(self) -> str:
        return f"{type(self).__name__.lstrip('_')}(name={self.name!r})"


class _Density(Observable):
    def shape(self, n_atoms: int) -> tuple[int, ...]:
        return (n_atoms,)

    def _weighted(self, present: bool) -> bool:
        return present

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

    def bind(self, n_atoms: int, batch: int, device: torch.device) -> Evaluate:
        size = 2**n_atoms
        if callable(self.weights):
            index = torch.arange(size, dtype=torch.int64, device=device)
            shifts = torch.arange(n_atoms - 1, -1, -1, dtype=torch.int64, device=device)
            bits = (index[:, None] >> shifts) & 1
            weights = _weights_tensor(self.weights(bits), size)
        else:
            weights = _weights_tensor(self.weights, size)
        weights = weights.to(device)
        return lambda readout: (readout.mapped @ weights, None)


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
    first)."""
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


def _bit_blocks(n_atoms: int, device: torch.device, width: int) -> list[tuple[int, torch.Tensor]]:
    """(start, bits) over the basis, bits [block, N] float64, block chosen so that a
    [width, block, N] product stays near _BLOCK elements."""
    size = 2**n_atoms
    block = max(1, min(size, _BLOCK // max(1, width * n_atoms)))
    shifts = torch.arange(n_atoms - 1, -1, -1, dtype=torch.int64, device=device)
    out = []
    for start in range(0, size, block):
        index = torch.arange(start, min(size, start + block), dtype=torch.int64, device=device)
        out.append((start, ((index[:, None] >> shifts) & 1).to(torch.float64)))
    return out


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
