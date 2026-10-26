"""`split` (WP2, agent A; plan §3): symmetric splittings of the cell step, their torch
implementations, and their error control.

For a cell with n_sub substeps, τ = dt/n_sub, and A = -iV (the interaction diagonal),
B = -iΣᵢhᵢ (the rotation layer ⊗ᵢuᵢ), a `Scheme` writes one substep as

    e^{c₀τA}·e^{b₁τB}·e^{c₁τA}···e^{b_SτB}·e^{c_SτA},   c₀ = c_S,

with uᵢ = exp(-i·hᵢ·b·τ) for each rotation weight b. Strang (order 2) is b = (1),
c = (1/2, 1/2); `FOURTH` is order 4. Neighbouring end phases merge, between substeps and
between cells (V is the same in every cell), so a run is one flat sequence of
n_t·n_sub·S steps, each a rotation layer followed by a phase.

Error control (plan §3, audit M2): for order p the estimate is 2^p/(2^p-1)·max_b ‖ψ_n - ψ_2n‖₂
at the end of the run (4/3 for Strang, 16/15 for order 4), plus the rounding over every
rotation layer. One pair at a probe n, in the asymptotic range, gives the smallest n_sub that
meets `tol` (the truncation falls as 1/n^p). The probe runs on every call and nothing is
cached, so a result is a function of the problem and the options alone, whatever ran
before.
"""

import itertools
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.utils.checkpoint

from cosmiq._errors import FormatError
from cosmiq.emulator import _kron
from cosmiq.emulator._hamiltonian import phase_factor, single_atom_u
from cosmiq.emulator._precision import (
    ROUNDING,
    ROUNDING_FOURTH,
    renormalize,
    rounding_error,
    row_norms,
)

BLOCK = 32
"""Cells whose factors are built in one batched op, at most."""
BLOCK_BYTES = 1 << 22
"""A block's operands, at most (fewer cells for a large batch): a run keeps one block per
rotation weight, forward and inverse, whatever n_t is."""
BUILD_BYTES = 36
"""Bytes per operand entry of the block being built: its complex128 products, their cast or
reordered copy, and the smaller products they're made from."""
U_PIECE = 1 << 13
"""(weight, row, cell, atom) entries of uᵢ built at once: the closed form's temporaries (and,
with a gradient, its recomputed graph) stay a few MiB whatever n_t is (`scheme_u`)."""
PROBE_ANGLE = 1.0
"""The probe's n keeps max(|Ω|, |Δᵢ|, the largest local field)·τ at or below this."""
ASYMPTOTIC = 0.05
"""A probe pair whose estimate is above this isn't trusted to extrapolate; n grows 4x."""
N_SUB_LIMIT = 1 << 20
TRUNCATION_MARGIN = 1.1
"""The truncation term's safety factor: Richardson's estimate is the leading term only, and
uniform antiblockade or fast-Δ drives showed the actual error up to 1.01x it."""
REF_CHUNK = 1 << 14
"""Amplitudes per piece of `torch-ref`'s backward reductions."""


@dataclass(frozen=True)
class Scheme:
    """One substep as rotation layers with weights `rotations` (fractions of τ), each followed
    by a phase of weight `phases[s + 1]`; `phases[0]` precedes the first."""

    name: str
    order: int
    rotations: tuple[float, ...]
    phases: tuple[float, ...]

    @property
    def stages(self) -> int:
        return len(self.rotations)

    @property
    def rotation_weights(self) -> tuple[float, ...]:
        """The distinct rotation weights, in order of appearance."""
        return tuple(dict.fromkeys(self.rotations))

    @property
    def reach(self) -> float:
        """The largest rotation weight: how far one stage steps."""
        return max(abs(b) for b in self.rotations)

    @property
    def merged(self) -> float:
        """The phase between two substeps: the last one's end plus the next one's start."""
        return self.phases[-1] + self.phases[0]

    @property
    def phase_weights(self) -> tuple[float, ...]:
        return tuple(dict.fromkeys((*self.phases, self.merged)))


def _composition(name: str, weights: tuple[float, ...]) -> Scheme:
    """Strang steps of the given weights, end to end, with their half-phases merged."""
    phases = [weights[0] / 2]
    phases += [(a + b) / 2 for a, b in itertools.pairwise(weights)]
    return Scheme(name, 4, weights, (*phases, weights[-1] / 2))


STRANG = Scheme("Strang", 2, (1.0,), (0.5, 0.5))
_W1 = 1 / (2 - 2 ** (1 / 3))
YOSHIDA = _composition("Yoshida", (_W1, 1 - 2 * _W1, _W1))
_P = 1 / (4 - 4 ** (1 / 3))
SUZUKI = _composition("Suzuki", (_P, _P, 1 - 4 * _P, _P, _P))
_A1, _A2, _A3 = 0.0792036964311957, 0.353172906049774, -0.0420650803577195
_B1, _B2 = 0.209515106613362, -0.143851773179818
_A4, _B3 = 1 - 2 * (_A1 + _A2 + _A3), 0.5 - (_B1 + _B2)
BLANES_MOAN = Scheme(
    "Blanes-Moan S6",
    4,
    (_B1, _B2, _B3, _B3, _B2, _B1),
    (_A1, _A2, _A3, _A4, _A3, _A2, _A1),
)
FOURTH = BLANES_MOAN
"""Order 4: the fewest rotation layers to a given error of the three, measured on the
benchmark's P-a sweep and on random drives (about 0.7x Suzuki's and 0.4x Yoshida's)."""


class Phases:
    """The interaction phases e^{-i·c·τ·V} of one τ, [P, D], by weight c."""

    def __init__(self, arrays: dict[float, torch.Tensor]) -> None:
        self.arrays = arrays

    @classmethod
    def build(
        cls, v: torch.Tensor, tau: float, dtype: torch.dtype, scheme: Scheme = STRANG
    ) -> "Phases":
        return cls({c: phase_factor(v, c * tau, dtype) for c in scheme.phase_weights})

    def __getitem__(self, weight: float) -> torch.Tensor:
        return self.arrays[weight]

    @property
    def half(self) -> torch.Tensor:
        return self.arrays[0.5]

    @property
    def full(self) -> torch.Tensor:
        return self.arrays[1.0]

    def to(self, dtype: torch.dtype) -> "Phases":
        return Phases({c: a.to(dtype) for c, a in self.arrays.items()})

    def conj(self) -> "Phases":
        return Phases({c: a.conj_physical() for c, a in self.arrays.items()})


def scheme_u(
    omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor, tau: float, scheme: Scheme
) -> torch.Tensor:
    """uᵢ for every rotation weight, [W, B, n_t, N, 2, 2], without autograd: built a piece of
    cells at a time (`u_pieces`), so the closed form's temporaries don't grow with n_t."""
    batch, cells, atoms = omega.shape
    out = torch.empty(
        len(scheme.rotation_weights),
        batch,
        cells,
        atoms,
        2,
        2,
        dtype=torch.complex128,
        device=omega.device,
    )
    with torch.no_grad():
        for piece in u_pieces(omega, scheme):
            out[:, :, piece] = _u_piece(
                omega[:, piece], phase[:, piece], detuning[:, piece], tau, scheme
            )
    return out


def tracked_scheme_u(
    omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor, tau: float, scheme: Scheme
) -> torch.Tensor:
    """`scheme_u` with autograd, for a gradient run: the same pieces, each checkpointed, so the
    closed form's graph isn't kept but recomputed in backward, a piece at a time (about 40
    [W, B, cells, N] intermediates each). The values are bitwise `scheme_u`'s."""
    pieces = [
        torch.utils.checkpoint.checkpoint(
            _u_piece,
            omega[:, piece],
            phase[:, piece],
            detuning[:, piece],
            tau,
            scheme,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        for piece in u_pieces(omega, scheme)
    ]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, 2)


def u_pieces(omega: torch.Tensor, scheme: Scheme) -> list[slice]:
    """The cells of each piece of u: at most U_PIECE entries (or one cell)."""
    batch, cells, atoms = omega.shape
    step = max(1, U_PIECE // max(1, len(scheme.rotation_weights) * batch * atoms))
    return [slice(c, c + step) for c in range(0, cells, step)]


def _u_piece(
    omega: torch.Tensor, phase: torch.Tensor, detuning: torch.Tensor, tau: float, scheme: Scheme
) -> torch.Tensor:
    weights = torch.tensor(scheme.rotation_weights, dtype=omega.dtype, device=omega.device)
    return single_atom_u(omega, phase, detuning, tau * weights[:, None, None, None])


class Runner(ABC):
    """A state being stepped forward, in whatever buffers a backend needs."""

    @property
    @abstractmethod
    def state(self) -> torch.Tensor:
        """The current state."""

    @abstractmethod
    def step(self, op: object, pre: torch.Tensor | None, post: torch.Tensor) -> None:
        """state ← post · layer · [pre ·] state."""


class BackRunner(ABC):
    """The backward sweep's pair [2, B, D], (ψ̄, λ): the rebuilt state conjugated, so that
    the reductions λᵀ·ψ̄ need no conjugate operand. It steps back through inverse layers."""

    @property
    @abstractmethod
    def state(self) -> torch.Tensor:
        """The current pair."""

    @abstractmethod
    def back(self, op: object, acc: object | None) -> None:
        """ψ̄ ← conj(layer⁻¹)·ψ̄ and λ ← layer⁻¹·λ; first, with `acc`, adds the layer's
        reductions to it."""


class Backend(ABC):
    """One way to apply a cell's rotation layer ⊗ᵢ uᵢ, and its inverse with the adjoint's
    reductions. `ops` and `inverse_ops` turn a block of cells' u [B, c, N, 2, 2] (complex128)
    into one operand per cell."""

    name = ""

    @abstractmethod
    def cell_entries(self, rows: int) -> int:
        """Complex entries of one cell's operands, for `rows` rows."""

    def buffer_bytes(
        self, batch: int, dtype: torch.dtype, weights: int, cells: int, *, backward: bool
    ) -> int:
        """At most the bytes of the backend's own buffers in a forward run (or, `backward`, in
        the reverse sweep of a pair): a block of `cells` cells' operands per rotation weight,
        with the complex128 products of the one being built, and the sweep's accumulators."""
        block = cells * self.cell_entries(2 * batch if backward else batch)
        item = torch.empty((), dtype=dtype).element_size()
        return (weights - 1) * block * item + block * BUILD_BYTES

    @abstractmethod
    def ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        """Each cell's operand for `runner`."""

    @abstractmethod
    def inverse_ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        """Each cell's operand for `back_runner`."""

    @abstractmethod
    def runner(self, state: torch.Tensor) -> Runner:
        """A runner that owns (and overwrites) `state`."""

    @abstractmethod
    def back_runner(self, pair: torch.Tensor) -> BackRunner:
        """A backward runner that owns (and overwrites) `pair`."""

    @abstractmethod
    def new_acc(self, weights: int, batch: int, atoms: int, device: torch.device) -> object:
        """An empty accumulator for one cell's reductions, for every rotation weight."""

    @abstractmethod
    def weight_acc(self, acc: object, weight: int) -> object:
        """The part of `acc` that one rotation weight's layers add to (for `back`)."""

    @abstractmethod
    def traces(self, acc: object) -> torch.Tensor:
        """Gᵢ = Σ Tr_{≠i}(λ·ψ^H) over the accumulated layers, [W, B, N, 2, 2] complex128."""

    @abstractmethod
    def zero(self, acc: object) -> None:
        """Empty `acc` in place, for the next cell."""


def inverse_pair(u: torch.Tensor) -> torch.Tensor:
    """[2, ..., 2, 2]: the inverse layer's factors for ψ̄ (uᵀ = conj(u†)) and for λ (u†)."""
    return torch.stack([u.transpose(-1, -2), u.mH.resolve_conj()], 0)


def _atom_view(x: torch.Tensor, atoms: int, i: int) -> torch.Tensor:
    return x.view(*x.shape[:-1], 1 << i, 2, 1 << (atoms - 1 - i))


def ref_rotate(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """(⊗ᵢ uᵢ)·x for x [..., D] and u [B, N, 2, 2] (x may carry a pair axis after B), one
    broadcast multiply-add per atom, out of place."""
    atoms, lead = u.shape[1], x.dim() - 2
    for i in range(atoms):
        view = _atom_view(x, atoms, i)
        ui = u[:, i].reshape(u.shape[0], *[1] * lead, 1, 2, 2, 1)
        # y[..., a, j, m] = u[j, 0]·x[..., a, 0, m] + u[j, 1]·x[..., a, 1, m]
        y = ui[..., 0, :] * view[..., None, 0, :]
        x = y.addcmul_(ui[..., 1, :], view[..., None, 1, :]).reshape(x.shape)
    return x


class _RefLayers:
    """Two buffers and, per atom, the views of y = u[:, 0]·x_g + u[:, 1]·x_r between them, so
    a layer is two elementwise ops per atom."""

    def __init__(self, state: torch.Tensor, atoms: int) -> None:
        self.buffers = (state, torch.empty_like(state))
        self.current, self.flips = 0, atoms % 2
        self.views: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        for first in (0, 1):
            layer = []
            for i in range(atoms):
                src = _atom_view(self.buffers[first ^ (i % 2)], atoms, i)
                dst = _atom_view(self.buffers[first ^ ((i + 1) % 2)], atoms, i)
                layer.append((src[..., None, 0, :], src[..., None, 1, :], dst))
            self.views.append(layer)

    @property
    def state(self) -> torch.Tensor:
        return self.buffers[self.current]

    def apply(self, coeffs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        for (g, r, dst), (c0, c1) in zip(self.views[self.current], coeffs, strict=True):
            torch.mul(c0, g, out=dst)
            dst.addcmul_(c1, r)
        self.current ^= self.flips


def _ref_coeffs(u: torch.Tensor, dtype: torch.dtype) -> list[object]:
    """Per cell, per atom: uᵢ's columns as [..., 1, 2, 1] factors, from u [..., c, N, 2, 2]
    (the leading dims are B, or 2, B for the backward pair)."""
    lead = u.dim() - 4
    cast = u.to(dtype).reshape(*u.shape[:-2], 1, 2, 2, 1)
    cells, atoms = u.shape[lead], u.shape[lead + 1]
    out: list[object] = []
    for c in range(cells):
        cell = cast.select(lead, c)
        out.append(
            [
                (cell.select(lead, i)[..., 0, :], cell.select(lead, i)[..., 1, :])
                for i in range(atoms)
            ]
        )
    return out


class _RefRunner(Runner):
    def __init__(self, state: torch.Tensor, atoms: int) -> None:
        self.layers = _RefLayers(state, atoms)

    @property
    def state(self) -> torch.Tensor:
        return self.layers.state

    def step(self, op: object, pre: torch.Tensor | None, post: torch.Tensor) -> None:
        if pre is not None:
            self.layers.state.mul_(pre)
        self.layers.apply(_pairs(op))
        self.layers.state.mul_(post)


class _RefBackRunner(BackRunner):
    def __init__(self, pair: torch.Tensor, atoms: int) -> None:
        self.layers = _RefLayers(pair, atoms)
        self.atoms = atoms

    @property
    def state(self) -> torch.Tensor:
        return self.layers.state

    def back(self, op: object, acc: object | None) -> None:
        if acc is not None:
            for i in range(self.atoms):
                view = _atom_view(self.layers.state, self.atoms, i)
                _ref_reduce(_tensor(acc)[:, i], view[1], view[0])
        self.layers.apply(_pairs(op))


def _ref_reduce(acc: torch.Tensor, lam: torch.Tensor, psi_bar: torch.Tensor) -> None:
    """acc[j, k] += Σ_{a,m} λ[a, j, m]·ψ̄[a, k, m] for [B, A, 2, M] views, in complex128, a
    piece of at most REF_CHUNK amplitudes at a time (so no state-sized temporaries)."""
    above, below = lam.shape[1], lam.shape[3]
    m_step = min(below, max(1, REF_CHUNK // 2))
    a_step = max(1, REF_CHUNK // (2 * m_step))
    for a0 in range(0, above, a_step):
        for m0 in range(0, below, m_step):
            piece = (slice(None), slice(a0, a0 + a_step), slice(None), slice(m0, m0 + m_step))
            wide = lam[piece].to(torch.complex128), psi_bar[piece].to(torch.complex128)
            acc += torch.einsum("bajm,bakm->bjk", *wide)


class RefBackend(Backend):
    """`torch-ref`: one broadcast multiply-add per atom. Simple; `ref_rotate` is the same
    layer written out of place, which plain autograd differentiates."""

    name = "torch-ref"

    def __init__(self, atoms: int) -> None:
        self.atoms = atoms

    def cell_entries(self, rows: int) -> int:
        return rows * self.atoms * 4

    def buffer_bytes(
        self, batch: int, dtype: torch.dtype, weights: int, cells: int, *, backward: bool
    ) -> int:
        total = super().buffer_bytes(batch, dtype, weights, cells, backward=backward)
        if not backward:
            return total
        size = 1 << self.atoms  # the reductions' pieces, widened, and einsum's copies of them
        return total + weights * batch * self.atoms * 64 + 64 * batch * min(size, REF_CHUNK)

    def ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        return _ref_coeffs(u, dtype)

    def inverse_ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        return _ref_coeffs(inverse_pair(u), dtype)

    def runner(self, state: torch.Tensor) -> Runner:
        return _RefRunner(state, self.atoms)

    def back_runner(self, pair: torch.Tensor) -> BackRunner:
        return _RefBackRunner(pair, self.atoms)

    def new_acc(self, weights: int, batch: int, atoms: int, device: torch.device) -> object:
        return torch.zeros(weights, batch, atoms, 2, 2, dtype=torch.complex128, device=device)

    def weight_acc(self, acc: object, weight: int) -> object:
        return _tensor(acc)[weight]

    def traces(self, acc: object) -> torch.Tensor:
        return _tensor(acc)

    def zero(self, acc: object) -> None:
        _tensor(acc).zero_()


class _KronRunner(Runner):
    def __init__(self, state: torch.Tensor, plan: list[tuple[int, int]]) -> None:
        self.cyclic = _kron.Cyclic(state, plan)

    @property
    def state(self) -> torch.Tensor:
        return self.cyclic.state

    def step(self, op: object, pre: torch.Tensor | None, post: torch.Tensor) -> None:
        if pre is not None:
            self.cyclic.state.mul_(pre)
        self.cyclic.apply(_tensors(op))
        self.cyclic.state.mul_(post)


class _KronBackRunner(BackRunner):
    def __init__(self, pair: torch.Tensor, plan: list[tuple[int, int]]) -> None:
        self.cyclic = _kron.Cyclic(pair, plan)

    @property
    def state(self) -> torch.Tensor:
        return self.cyclic.state

    def back(self, op: object, acc: object | None) -> None:
        self.cyclic.apply(_tensors(op), None if acc is None else _tensors(acc))


class KronBackend(Backend):
    """`torch-kron`: five atoms per batched GEMM (`_kron`)."""

    name = "torch-kron"

    def __init__(self, atoms: int) -> None:
        self.plan = _kron.groups(atoms)

    def cell_entries(self, rows: int) -> int:
        return rows * sum(1 << 2 * k for _, k in self.plan)  # the 2^k x 2^k factors

    def buffer_bytes(
        self, batch: int, dtype: torch.dtype, weights: int, cells: int, *, backward: bool
    ) -> int:
        total = super().buffer_bytes(batch, dtype, weights, cells, backward=backward)
        if not backward:
            return total
        total += weights * 16 * self.cell_entries(batch)  # the accumulators G_g
        if dtype == torch.complex64:  # each group's float32 runs, in both layouts
            atoms = sum(k for _, k in self.plan)
            for _, k in self.plan:
                rows = (1 << atoms) >> k
                total += 2 * batch * max(1, rows // _kron.REDUCE_ROWS) * 8 << 2 * k
        return total

    def ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        mats = [m.to(dtype) for m in _kron.kron_factors(u, self.plan)]
        return [[m[:, c] for m in mats] for c in range(u.shape[1])]

    def inverse_ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        # [c, 2B, K, K]: each cell's inverse factors for ψ̄ then λ, contiguous per cell.
        mats = []
        for m in _kron.kron_factors(inverse_pair(u), self.plan):  # [2, B, c, K, K]
            k = m.shape[-1]
            mats.append(m.to(dtype).permute(2, 0, 1, 3, 4).reshape(u.shape[1], -1, k, k))
        return [[m[c] for m in mats] for c in range(u.shape[1])]

    def runner(self, state: torch.Tensor) -> Runner:
        return _KronRunner(state, self.plan)

    def back_runner(self, pair: torch.Tensor) -> BackRunner:
        return _KronBackRunner(pair, self.plan)

    def new_acc(self, weights: int, batch: int, atoms: int, device: torch.device) -> object:
        return [
            torch.zeros(weights, batch, 1 << k, 1 << k, dtype=torch.complex128, device=device)
            for _, k in self.plan
        ]

    def weight_acc(self, acc: object, weight: int) -> object:
        return [a[weight] for a in _tensors(acc)]

    def traces(self, acc: object) -> torch.Tensor:
        groups = _tensors(acc)
        weights, batch = groups[0].shape[:2]
        flat = [a.view(weights * batch, *a.shape[2:]) for a in groups]
        return _kron.atom_traces(flat, self.plan).view(weights, batch, -1, 2, 2)

    def zero(self, acc: object) -> None:
        for a in _tensors(acc):
            a.zero_()


def _tensor(op: object) -> torch.Tensor:
    return cast(torch.Tensor, op)


def _tensors(op: object) -> list[torch.Tensor]:
    return cast(list[torch.Tensor], op)


def _pairs(op: object) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return cast(list[tuple[torch.Tensor, torch.Tensor]], op)


class Steps:
    """A run as its flat sequence of steps (cell, substep, stage), with each cell's operands
    built a block of cells at a time, per rotation weight, forward or inverse."""

    def __init__(
        self,
        backend: Backend,
        u: torch.Tensor,
        phases: Phases,
        n_sub: int,
        dtype: torch.dtype,
        scheme: Scheme = STRANG,
    ) -> None:
        self.backend, self.n_sub, self.dtype = backend, n_sub, dtype
        self.scheme = scheme
        weights = scheme.rotation_weights
        self.weight = [weights.index(b) for b in scheme.rotations]
        """Each stage's rotation weight."""
        self.post_weights = [*scheme.phases[1:-1], scheme.merged]
        """Each stage's following phase weight (the last stage's merges with the next)."""
        self.stages = scheme.stages
        self.per_cell = n_sub * self.stages
        self._phase_weights = list(phases.arrays)
        self._blocks: dict[tuple[bool, int], tuple[int, list[object]]] = {}
        self.unpack([u, *phases.arrays.values()])
        self.n_cells = int(self.u.shape[2])
        self.count = self.n_cells * self.per_cell
        self.block = block_cells(backend, int(self.u.shape[1]))
        """Cells a block."""

    def unpack(self, tensors: Sequence[torch.Tensor]) -> None:
        """Take u ([B, n_t, N, 2, 2] or [W, ...]) and the phase arrays (in `pack`'s order)."""
        u, *arrays = tensors
        self.u = u if u.dim() == 6 else u[None]
        """[W, B, n_t, N, 2, 2]: uᵢ per rotation weight."""
        self.phases = Phases(dict(zip(self._phase_weights, arrays, strict=True)))
        self.post = [self.phases[c] for c in self.post_weights]
        scheme = self.scheme
        self.start, self.end = self.phases[scheme.phases[0]], self.phases[scheme.phases[-1]]

    def pack(self) -> list[torch.Tensor]:
        """u and the phase arrays, which the steps then let go of (`release`): a gradient run
        hands them to autograd to save, and `unpack`s them for its backward pass."""
        tensors = [self.u, *self.phases.arrays.values()]
        self.release()
        return tensors

    def release(self) -> None:
        """Drop u, the phases and the operands built from them."""
        del self.u, self.phases, self.post, self.start, self.end
        self._blocks.clear()

    def op(self, cell: int, weight: int, *, inverse: bool = False) -> object:
        """Cell `cell`'s operand for a rotation weight; the last block built is kept, per
        weight, forward and inverse."""
        size = self.block
        block, key = cell // size, (inverse, weight)
        if key not in self._blocks or self._blocks[key][0] != block:
            self._blocks.pop(key, None)  # its memory, before the next block is built
            u = self.u[weight, :, block * size : (block + 1) * size]
            make = self.backend.inverse_ops if inverse else self.backend.ops
            self._blocks[key] = (block, make(u, self.dtype))
        return self._blocks[key][1][cell % size]

    def after(self, j: int) -> torch.Tensor:
        """The phase that follows step j."""
        return self.end if j == self.count - 1 else self.post[j % self.stages]

    def forward(
        self,
        x: torch.Tensor,
        start: int,
        stop: int,
        keep: Callable[[int, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        """Steps [start, stop) on x, which the caller hands over (it's overwritten). Step 0
        starts with the first phase. `keep(j, state)` sees the state after each step."""
        runner = self.backend.runner(x)
        for j in range(start, stop):
            stage = j % self.stages
            op = self.op(j // self.per_cell, self.weight[stage])
            runner.step(op, self.start if j == 0 else None, self.after(j))
            if keep is not None:
                keep(j, runner.state)
        return runner.state


def block_cells(backend: Backend, batch: int) -> int:
    """Cells a block of operands: BLOCK, or fewer when a cell's operands for the backward's
    pair (2B rows, in complex128) are large, so a block stays within BLOCK_BYTES (or one
    cell)."""
    return max(1, min(BLOCK, BLOCK_BYTES // max(1, 16 * backend.cell_entries(2 * batch))))


def integrate(
    backend: Backend,
    u: torch.Tensor,
    psi0: torch.Tensor,
    phases: Phases,
    n_sub: int,
    scheme: Scheme = STRANG,
) -> torch.Tensor:
    """ψ(T) from ψ₀ [B, D], without autograd."""
    steps = Steps(backend, u, phases, n_sub, psi0.dtype, scheme)
    with torch.no_grad():
        return finish(steps.forward(psi0.clone(), 0, steps.count), row_norms(psi0))


def finish(state: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """A run's last step: in complex64, ψ(T) rescaled to ψ₀'s norms (`renormalize`)."""
    if state.dtype == torch.complex64:
        renormalize(state, norms)
    return state


@dataclass(frozen=True)
class Choice:
    n_sub: int
    error: float
    """This run's estimate at n_sub: truncation plus rounding."""
    seconds: float
    state: torch.Tensor | None
    """ψ(T) at n_sub when the probe already computed it."""
    probe: int
    """The n of the probe pair the estimate came from."""
    meets: bool
    """False when no n_sub brings the estimate within tol (rounding grows with the steps)."""
    minimal: int
    """The smallest n_sub that meets tol (or the best one): n_sub is larger only when a probe
    run with more substeps was used for free."""
    settled: bool = True
    """False when the probe pair wasn't in the asymptotic range and wasn't allowed to grow:
    then n_sub is only a guess."""


def rounding_rate(atoms: int, n_cells: int, dtype: torch.dtype, scheme: Scheme = STRANG) -> float:
    """The rounding term per substep of every cell: a run of n_sub substeps carries
    rounding_rate·n_sub (`_precision.rounding_error`, per rotation layer, with the scheme's
    measured κ)."""
    kappa = ROUNDING_FOURTH if scheme.order == 4 else ROUNDING
    return rounding_error(atoms, n_cells * scheme.stages, dtype, kappa)


def choose_n_sub(
    *,
    bound: tuple[float, float, float],
    dt: float,
    tol: float,
    rounding: float,
    run: Callable[[int], torch.Tensor],
    order: int = 2,
    reach: float = 1.0,
    grow: bool = True,
    inflate: bool = True,
) -> Choice:
    """The smallest n_sub whose estimate, truncation a/n^p plus rounding·n, meets `tol`, from
    a probe pair run on this very problem (or the probe's own n or 2n when that's no smaller
    and still meets it, since its state is already there); or, when none does, the n_sub
    with the smallest estimate. `run(n)` gives ψ(T) at n substeps of a method of order
    p = `order`; `bound` is max|Ω|, max|Δᵢ| and the largest local field (rad/µs), and `reach`
    the largest rotation
    weight of a substep (the probe keeps reach·τ·max(bound) ≤ PROBE_ANGLE). A pair outside
    the asymptotic range grows n 4x, unless `grow` is False (a quick look). With `inflate`
    False (a gradient run, whose backward pays for every step), a probe run is used only
    when its n is the smallest. The truncation carries a TRUNCATION_MARGIN. Nothing is
    remembered between calls, so the answer depends only on the problem, `tol`, the method
    and the dtype."""
    start = time.perf_counter()
    p, n = order, max(1, math.ceil(dt * max(bound) * reach / PROBE_ANGLE))
    while True:
        coarse, fine = run(n), run(2 * n)
        error = 2.0**p / (2.0**p - 1) * float(row_norms(coarse - fine).max())
        best = max(1, math.ceil(n * (error / tol) ** (1 / p)))
        settled = error <= ASYMPTOTIC or best <= n
        if settled or not grow or 4 * n > N_SUB_LIMIT:
            break
        n *= 4
    a = TRUNCATION_MARGIN * error * float(n) ** p
    best = max(1, math.ceil(n * (TRUNCATION_MARGIN * error / tol) ** (1 / p)))

    def total(m: int) -> float:
        return a / float(m) ** p + rounding * m

    # total is convex in n: its minimum is near (p·a/rounding)^(1/(p+1)), and it falls before.
    low = math.floor((p * a / rounding) ** (1 / (p + 1))) if a > 0 else 1
    floor_n = min((max(1, low), low + 1), key=total)
    meets = total(floor_n) <= tol
    if not meets:
        best = floor_n
    elif total(best) > tol:
        lo, hi = best, floor_n  # total(lo) > tol >= total(hi)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if total(mid) > tol else (lo, mid)
        best = hi
    if best > N_SUB_LIMIT:
        raise FormatError(
            f"tol={tol:g} needs about {best} substeps per cell (the estimate is {error:.2e} at"
            f" {n}); loosen tol, or use method='krylov' when no gradient is needed"
        )
    # A probe run with at least n_sub substeps that still meets tol is free: use it.
    minimal, state = best, None
    for m, run_state in ((n, coarse), (2 * n, fine)):
        if m == best or (inflate and meets and best < m and total(m) <= tol):
            best, state = m, run_state
            break
    seconds = time.perf_counter() - start
    return Choice(best, total(best), seconds, state, n, meets, minimal, settled)


def drive_bound(
    omega: torch.Tensor, detuning: torch.Tensor, local: float
) -> tuple[float, float, float]:
    """max|Ω|, max|Δᵢ| and the largest local field, rad/µs: what sets the probe's n."""
    with torch.no_grad():
        return (float(omega.abs().max()), float(detuning.abs().max()), local)
