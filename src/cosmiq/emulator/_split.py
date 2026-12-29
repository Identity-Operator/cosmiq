"""`split` (WP2, agent A; plan §3): symmetric splittings of the cell step, their torch
implementations, and their error control.

For a cell with n_sub substeps, τ = dt/n_sub, and A = -iV (the interaction diagonal),
B = -iΣᵢhᵢ (the rotation layer ⊗ᵢuᵢ), a `Scheme` writes one substep as

    e^{c₀τA}·e^{b₁τB}·e^{c₁τA}···e^{b_SτB}·e^{c_SτA},   c₀ = c_S,

with uᵢ = exp(-i·hᵢ·b·τ) for each rotation weight b. Strang (order 2) is b = (1),
c = (1/2, 1/2); `FOURTH` is order 4. Neighbouring end phases merge, between substeps and
between cells (V is the same in every cell), so a run is one flat sequence of
n_t·n_sub·S steps, each a rotation layer followed by a phase.

Error control: the kept run is one of a probe pair (n/2, n),
the fine one unless a gradient run's coarse one already meets `tol`, and its estimate is
Richardson's on that pair, max_b ‖ψ_n/2 - ψ_n‖₂/(2^p - 1) for the fine run of order p (1/3 for
Strang, 1/15 for order 4) with a margin, plus the rounding over every rotation layer (`control`).
Both runs of the pair keep a substep's angle where that estimate measured honest. It's an
empirically honest leading-term estimate, not a bound. A pair that misses `tol` predicts the n
that meets it (the truncation falls as 1/n^p), and the next pair reuses the fine run. The probes
run on every call and nothing is cached, so a result is a function of the problem and the
options alone, whatever ran before.
"""

import itertools
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

import torch
from torch.autograd.function import once_differentiable

from cosmiq._errors import refuse
from cosmiq.emulator import _kron
from cosmiq.emulator._contracts import Boundary, Rerun
from cosmiq.emulator._hamiltonian import phase_factor, single_atom_u
from cosmiq.emulator._precision import (
    PER_ATOM_ROUNDING,
    PER_ATOM_ROUNDING_FOURTH,
    ROUNDING,
    ROUNDING_FOURTH,
    column_step,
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
"""Both runs of a reported probe pair keep max(|Ω|, |Δᵢ|, reach·L)·τ at or below this
(`least_n`), L the largest local field and reach the scheme's largest stage (1 for Strang, 0.43
for the fourth-order scheme): the single-atom terms over the whole substep, the interaction
over a stage. With only the fine run held to it, the coarse one could sit before Richardson's
asymptotic range, and the fine run's estimate could come out low. Ω and Δ are held over the
whole substep because over a stage only, the estimate could come out lower still and the
fourth-order scheme needed larger margins. Holding the interaction over the whole substep too
gained nothing measurable and made small grids slower."""
ASYMPTOTIC = 0.05
"""A probe pair whose coarse run's estimate is above this isn't trusted to predict n; the next
pair doubles it."""
REUSE = 1.25
"""A pair's fine run has at least this many times its coarse run's substeps: a smaller ratio r
amplifies the noise in ψ_c - ψ_n by 1/(r^p - 1)."""
GROWTH = 8
"""The most a pair grows n beyond twice the last fine run's, from a predicted value."""
N_SUB_LIMIT = 1 << 20
TRUNCATION_MARGIN = {2: 1.2, 4: 1.25}
"""The truncation term's safety factor, per order: Richardson's estimate of a pair's fine run is
the leading term only, and the next one (1/n² smaller, for these symmetric schemes) can work
against it. Measured on every pair the control can report (1,998 problems: N = 2-8, 3-300
cells, 1-50 ns, Δ up to 2π·20 MHz, against exact states), the margin needed was, with the
coarse run at 2, 3, 4 and more substeps: 1.07, 1.03, 1.02 and 1.03 for Strang; 1.09, 1.04,
1.02 and 1.03 for the fourth-order scheme. These leave at least 12% over the worst."""
FEWEST = 2
"""The fewest substeps a pair's coarse run has for its fine run's estimate to be reported: at
one substep either scheme can be short of its asymptotic range (error ratios to two substeps of
10.7 for the fourth-order scheme, not 16, and 3.5 for Strang, not 4, where the fine run's
estimate needed margins of 1.52 and 1.20). The coarse run's own estimate measured honest there
(worst 0.93 at the margin 1.1), so a pair (1, 2) still reports its coarse run."""
CONSTANTS = {2: 0.0022, 4: 3.5e-7}
"""K in `guess`'s truncation model, per order: medians of the measured errors (Strang and
Blanes-Moan against dense) on 160 random problems (N = 2-8, 5-300 cells, 1-10 ns, 4-9 µm,
smooth and random drives), and of their Richardson constants at N = 10-20 (25 cells, chains
at 6 µm, 2-row grids at 5 µm). 90% of the n it predicts were within 0.57-1.55x of the measured
(order 4: 0.5-1.5x)."""
FINE_AT_ONE: dict[int, float] = {2: 1.35, 4: 1.71}
"""The margin m per order: at a trusted (1, 2) pair whose coarse run misses tol, the fine
run's estimate is m·‖ψ₁ - ψ₂‖/(2^p - 1) plus its rounding, and it's kept when that meets tol.
m is 12% above the largest margin the fine run of a (1, 2) pair needed in two calibrations,
rounded up: one on TRUNCATION_MARGIN's problems, and one against the exact cell model on
problems of 2-8 atoms (TRUNCATION_MARGIN's family plus problems at large τ·Ω). A held-out
check at larger N found no under-estimate. An order without an entry doesn't use the rule."""
REF_CHUNK = 1 << 14
"""Amplitudes per piece of `torch-ref`'s backward reductions."""
PER_ATOM_BACKENDS = ("torch-ref", "triton", "rust")
"""The backends whose rotation layer applies each atom's 2 x 2 factor in turn (`RefBackend`,
`_triton.TritonBackend`'s forward pass and the `rust` engine), so `rounding_rate` gives them
`PER_ATOM_ROUNDING`. Names, since `_triton` imports this module."""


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


class Source(NamedTuple):
    """What lazy `Phases` are built from: V [P, D] float64, τ, the damping [D] or None, the
    storage dtype, and the phase weights c in order."""

    v: torch.Tensor
    tau: float
    damping: torch.Tensor | None
    dtype: torch.dtype
    weights: tuple[float, ...]


class Phases:
    """The interaction phases e^{-i·c·τ·V} of one τ, [P, D], by weight c.

    Built lazily: `build` keeps V, τ and the damping (`source`), and the arrays are made on
    first use. The `rust` backend never uses them (it builds the phase from V's couplings
    itself), so a run there holds no phase array at all."""

    def __init__(
        self, arrays: dict[float, torch.Tensor] | None = None, source: Source | None = None
    ) -> None:
        self._arrays = arrays
        self.source = source
        """What the arrays are built from, when `build` made these phases."""
        self.native: tuple[torch.Tensor, torch.Tensor | None] | None = None
        """The `rust` backend's operands, made once: the couplings J [P, N, N] and the
        damping's rates [N] or None (`_rust._plan`)."""

    @property
    def arrays(self) -> dict[float, torch.Tensor]:
        if self._arrays is None:
            src = cast(Source, self.source)  # one of the two is always given
            self._arrays = {
                c: phase_factor(src.v, c * src.tau, src.dtype, src.damping) for c in src.weights
            }
        return self._arrays

    @property
    def weights(self) -> list[float]:
        """The phase weights c, in the arrays' order."""
        if self._arrays is not None:
            return list(self._arrays)
        return list(cast(Source, self.source).weights)

    @classmethod
    def build(
        cls,
        v: torch.Tensor,
        tau: float,
        dtype: torch.dtype,
        scheme: Scheme = STRANG,
        damping: torch.Tensor | None = None,
    ) -> "Phases":
        """`damping` ([D], d(x) = Σᵢ Γᵢ·sᵢ(x)) adds H_eff's damping to every phase stage, as
        a magnitude (`phase_factor`)."""
        return cls(source=Source(v, tau, damping, dtype, tuple(scheme.phase_weights)))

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

    def rows(self, index: torch.Tensor) -> "Phases":
        """These phases for rows `index` of the batch (shared ones, P = 1, as they are): lazy
        ones stay lazy, with the native operands when they're made."""

        def pick(a: torch.Tensor) -> torch.Tensor:
            return a if a.shape[0] == 1 else a.index_select(0, index.to(a.device))

        arrays = None if self._arrays is None else {c: pick(a) for c, a in self._arrays.items()}
        source = None if self.source is None else self.source._replace(v=pick(self.source.v))
        out = Phases(arrays, source)
        if self.native is not None:
            couplings, gamma = self.native
            out.native = (pick(couplings), gamma)
        return out

    def conj(self) -> "Phases":
        return Phases({c: a.conj_physical() for c, a in self.arrays.items()})


def scheme_u(
    omega: torch.Tensor,
    phase: torch.Tensor,
    detuning: torch.Tensor,
    tau: float,
    scheme: Scheme,
    *,
    native: bool = False,
) -> torch.Tensor:
    """uᵢ for every rotation weight, [W, B, n_t, N, 2, 2], without autograd: built a piece of
    cells at a time (`u_pieces`), so the closed form's temporaries don't grow with n_t.
    `native`: the run is on the `rust` backend, whose engine builds them (float64 on the CPU:
    the same closed form, to rounding)."""
    from cosmiq.emulator import _rust

    if native and _rust.native_u(omega, phase):
        return _rust.scheme_u(omega, phase, detuning, [tau * w for w in scheme.rotation_weights])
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
    omega: torch.Tensor,
    phase: torch.Tensor,
    detuning: torch.Tensor,
    tau: float,
    scheme: Scheme,
    *,
    native: bool = False,
) -> torch.Tensor:
    """`scheme_u` with autograd, for a gradient run: the same pieces, each one's graph not kept
    but rebuilt in backward, a piece at a time (about 40 [W, B, cells, N] intermediates each;
    `_Rebuilt`). The values are bitwise `scheme_u`'s (with the same `native`); natively, the
    cotangents come from the engine in one loop (`_rust.TrackedU`)."""
    from cosmiq.emulator import _rust

    if native and _rust.native_u(omega, phase):
        taus = [tau * w for w in scheme.rotation_weights]
        out: torch.Tensor = _rust.TrackedU.apply(omega, phase, detuning, taus)  # type: ignore[no-untyped-call,unused-ignore]
        return out
    pieces = [
        _Rebuilt.apply(omega[:, piece], phase[:, piece], detuning[:, piece], tau, scheme)  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
        for piece in u_pieces(omega, scheme)
    ]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, 2)


class _Rebuilt(torch.autograd.Function):
    """One piece of uᵢ's closed form, its graph rebuilt in backward: what
    torch.utils.checkpoint does, without the import of torch._dynamo its first call makes
    (it's wrapped in `torch._disable_dynamo`: about 1 s with torch 2.2 on the CPU)."""

    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any,
        omega: torch.Tensor,
        phase: torch.Tensor,
        detuning: torch.Tensor,
        tau: float,
        scheme: Scheme,
    ) -> torch.Tensor:
        ctx.save_for_backward(omega, phase, detuning)
        ctx.tau, ctx.scheme = tau, scheme
        return _u_piece(omega, phase, detuning, tau, scheme)

    @staticmethod
    @once_differentiable  # type: ignore[untyped-decorator,unused-ignore]
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        inputs = [
            t.detach().requires_grad_(need)
            for t, need in zip(ctx.saved_tensors, ctx.needs_input_grad[:3], strict=True)
        ]
        with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]
            out = _u_piece(inputs[0], inputs[1], inputs[2], ctx.tau, ctx.scheme)
            # Re Σ conj(grad)·u has `grad` for u's cotangent: bitwise the same products as
            # autograd.grad(out, ..., grad), whose grad_outputs import torch.fx's symbolic
            # shapes (and sympy) on a first call, about 0.6 s.
            loss = (out * grad.conj()).real.sum()
        wanted = [t for t in inputs if t.requires_grad]
        grads = iter(torch.autograd.grad(loss, wanted))
        return (*(next(grads) if t.requires_grad else None for t in inputs), None, None)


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

    def run(self, steps: Iterable[tuple[object, torch.Tensor]], pre: torch.Tensor | None) -> None:
        """`step` for each (op, post) in turn, with `pre` before the first (and, with no
        steps, alone)."""
        for op, post in steps:
            self.step(op, pre, post)
            pre = None
        if pre is not None:
            self.state.mul_(pre)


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

    def weight_ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[list[object]]:
        """`ops` for every rotation weight of a block, u [W, B, c, N, 2, 2]: one list per
        weight, built in turn, as `Steps` built them one weight at a time."""
        return [self.ops(part, dtype) for part in u.unbind(0)]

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

    def run(self, steps: Iterable[tuple[object, torch.Tensor]], pre: torch.Tensor | None) -> None:
        self.cyclic.layers(cast(Iterable[tuple[Sequence[torch.Tensor], torch.Tensor]], steps), pre)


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
            if dtype == torch.complex128 and type(self).ops is KronBackend.ops:
                # C1-c's all-weights build (`weight_ops`): every weight's block is built at
                # once, so the block being built is W weights' entries, each at BUILD_BYTES,
                # not one weight's beside W - 1 built ones. Measured (0.2.0 integration box,
                # N = 10, order 4, B = 2, 200 cells, no gradient): a peak of 15,538,176 bytes
                # against 10,033,152 when built a weight at a time.
                total += (weights - 1) * cells * self.cell_entries(batch) * (BUILD_BYTES - 16)
            return total
        total += weights * 16 * self.cell_entries(batch)  # the accumulators G_g
        if dtype == torch.complex64:  # each group's float32 runs, in both layouts
            atoms = sum(k for _, k in self.plan)
            for _, k in self.plan:
                rows = (1 << atoms) >> k
                total += 2 * batch * max(1, rows // _kron.REDUCE_ROWS) * 8 << 2 * k
        return total

    def ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        # A cell's operand: per group, a [B, K, K] view of one [B, c, K, K], `kron_factors`'
        # products cast to dtype (`_kron.kron_blocks` builds them, bitwise).
        return _per_cell(_kron.kron_blocks(u, self.plan, dtype), 1)

    def weight_ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[list[object]]:
        """Every weight's in one build, [W, B, c, K, K] per group (0.2.0 C1-c), when no cast
        follows (complex128); `buffer_bytes` counts BUILD_BYTES per entry for all W weights
        (the integration box measured the build above (W - 1) blocks and one weight's
        BUILD_BYTES). In complex64 each weight's cast would come on top, so the weights are
        built in turn; a backend with operands of its own (`triton`) builds its own."""
        if type(self).ops is not KronBackend.ops or dtype != u.dtype:
            return super().weight_ops(u, dtype)
        mats = _kron.kron_blocks(u, self.plan, dtype)
        return [_per_cell([m[w] for m in mats], 1) for w in range(len(u))]

    def inverse_ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        # [c, 2B, K, K]: each cell's inverse factors for ψ̄ then λ, contiguous per cell, built
        # in that layout ([c, 2, B] leading), with no reordered copy.
        mats = _kron.kron_blocks(inverse_pair(u), self.plan, dtype, order=(2, 0, 1))
        return _per_cell([m.flatten(1, 2) for m in mats], 0)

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


def _per_cell(mats: Sequence[torch.Tensor], dim: int) -> list[object]:
    """Each cell's operand, the tuple of every group's factors for it: views along `dim`."""
    return list(zip(*(m.unbind(dim) for m in mats), strict=True))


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
        self._phase_weights = phases.weights
        self._blocks: dict[tuple[bool, int], tuple[int, list[object]]] = {}
        self.fused = bool(
            getattr(backend, "fused", False)
            and phases.source is not None
            and dtype == torch.complex128
        )
        """The native path: the phases stay lazy (`Phases.source`), never materialised."""
        if self.fused:
            self._lazy_phases = phases
            self.unpack([u])
        else:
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
        if getattr(self, "fused", False):
            self.phases = self._lazy_phases
            return
        self.phases = Phases(dict(zip(self._phase_weights, arrays, strict=True)))
        self.post = [self.phases[c] for c in self.post_weights]
        scheme = self.scheme
        self.start, self.end = self.phases[scheme.phases[0]], self.phases[scheme.phases[-1]]
        self._substep = list(zip(self.weight, self.post, strict=True))
        """One substep's (rotation weight, following phase), stage by stage."""

    def pack(self) -> list[torch.Tensor]:
        """u and the phase arrays, which the steps then let go of (`release`): a gradient run
        hands them to autograd to save, and `unpack`s them for its backward pass."""
        tensors = [self.u] if self.fused else [self.u, *self.phases.arrays.values()]
        self.release()
        return tensors

    def release(self) -> None:
        """Drop u, the phases and the operands built from them."""
        for name in ("u", "phases", "post", "start", "end", "_substep"):
            self.__dict__.pop(name, None)
        self._blocks.clear()

    def __getattr__(self, name: str) -> Any:
        # fused mode: the torch fallbacks (checkpointing, a per-cell callback) ask for the
        # phase operands; they are materialised from the lazy phases then, once
        if name in ("post", "start", "end", "_substep") and self.__dict__.get("fused"):
            phases = self.__dict__["phases"]
            scheme = self.__dict__["scheme"]
            post = [phases[c] for c in self.__dict__["post_weights"]]
            self.__dict__.update(
                post=post,
                start=phases[scheme.phases[0]],
                end=phases[scheme.phases[-1]],
                _substep=list(zip(self.__dict__["weight"], post, strict=True)),
            )
            return self.__dict__[name]
        raise AttributeError(name)

    def op(self, cell: int, weight: int, *, inverse: bool = False) -> object:
        """Cell `cell`'s operand for a rotation weight; the last block built is kept, per
        weight, forward and inverse. A forward block is built for every weight at once
        (`Backend.weight_ops`), an inverse one per weight."""
        size = self.block
        block, key = cell // size, (inverse, weight)
        entry = self._blocks.get(key)
        if entry is None or entry[0] != block:
            cells = slice(block * size, (block + 1) * size)
            if inverse:
                self._blocks.pop(key, None)  # its memory, before the next block is built
                entry = (block, self.backend.inverse_ops(self.u[weight, :, cells], self.dtype))
                self._blocks[key] = entry
            else:
                for w in range(len(self.u)):
                    self._blocks.pop((False, w), None)
                built = self.backend.weight_ops(self.u[:, :, cells], self.dtype)
                for w, ops in enumerate(built):
                    self._blocks[False, w] = (block, ops)
                entry = self._blocks[key]
        return entry[1][cell - block * size]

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
        starts with the first phase. `keep(j, state)` sees the state after each step.

        Without `keep` the steps go to the runner (`Runner.run`) a block of whole cells at a
        time, the block's operand lists fetched once, and a part of a cell (or the run's last
        cell) on its own (0.2.0 C1-d): the same ops on the same tensors in the same order as
        step by step. No step sequence outlives its call, so a block's operands are let go of
        before the next block is built."""
        if keep is None and self.fused:
            from cosmiq.emulator import _rust

            if _rust.native(x):
                return _rust.forward(self, x, start, stop)
        runner = self.backend.runner(x)
        if keep is not None:
            for j in range(start, stop):
                stage = j % self.stages
                op = self.op(j // self.per_cell, self.weight[stage])
                runner.step(op, self.start if j == 0 else None, self.after(j))
                del op  # so a block is let go of before the next one is built
                keep(j, runner.state)
            return runner.state
        per_cell, size, j = self.per_cell, self.block, start
        while j < stop:
            cell, first = divmod(j, per_cell)
            pre = self.start if j == 0 else None
            # Cells [cell, whole) run whole: within this block, before stop, and not the last.
            whole = min((cell // size + 1) * size, stop // per_cell, self.n_cells - 1)
            if first == 0 and whole > cell:
                runner.run(self._cells(cell, whole), pre)
                j = whole * per_cell
                continue
            last = min(per_cell, stop - cell * per_cell)  # steps [first, last) of this cell
            if cell * per_cell + last == self.count:  # the run's last step: its own phase
                runner.run(self._layers(cell, first, last - 1), pre)
                runner.run(self._layers(cell, last - 1, last, self.end), None)
            else:
                runner.run(self._layers(cell, first, last), pre)
            j = cell * per_cell + last
        return runner.state

    def _cells(self, first: int, last: int) -> Iterator[tuple[object, torch.Tensor]]:
        """The steps of the whole cells [first, last), all in one block, as (operand,
        following phase): the block's operands per weight fetched once."""
        base = first - first % self.block
        rows: list[list[object]] = []
        for w in range(len(self.u)):
            self.op(first, w)
            rows.append(self._blocks[False, w][1][first - base : last - base])
        substep, n_sub = self._substep, self.n_sub
        cells = ([(ops[w], p) for w, p in substep] for ops in zip(*rows, strict=True))
        if n_sub == 1:
            return itertools.chain.from_iterable(cells)
        repeated = (itertools.chain.from_iterable(itertools.repeat(c, n_sub)) for c in cells)
        return itertools.chain.from_iterable(repeated)

    def _layers(
        self, cell: int, first: int, last: int, post: torch.Tensor | None = None
    ) -> Iterator[tuple[object, torch.Tensor]]:
        """Steps [first, last) of cell `cell` as (operand, following phase), its operands
        fetched once per weight; with `post`, every step is followed by that phase instead."""
        stages = self.stages
        weights = {self.weight[s % stages] for s in range(first, min(last, first + stages))}
        ops = {w: self.op(cell, w) for w in sorted(weights)}
        substep = [(ops.get(w), p if post is None else post) for w, p in self._substep]
        steps = itertools.chain.from_iterable(itertools.repeat(substep, self.n_sub))
        return itertools.islice(steps, first, last)

    def rows(self, rows: torch.Tensor, cell: int) -> "Steps":
        """Cell `cell` alone for rows `rows` (int64) of the batch, as steps of their own: the
        cell run again from other states (`integrate_cells`'s `rerun`). Each row's operands
        and phases are its own, so its steps are those of the whole batch's cell."""
        index = rows.to(self.u.device)
        u = self.u.index_select(1, index)[:, :, cell : cell + 1]
        phases = self.__dict__["phases"]
        return Steps(self.backend, u, phases.rows(index), self.n_sub, self.dtype, self.scheme)

    def cell(self, runner: Runner, cell: int) -> None:
        """Cell `cell`'s steps on `runner`, whole: its first phase before them and its last
        after, merged with neither neighbour, so a callback may act between cells
        (`integrate_cells`)."""
        last = self.per_cell - 1
        runner.run(self._layers(cell, 0, last), self.start if last else None)
        runner.run(self._layers(cell, last, last + 1, self.end), None if last else self.start)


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


def integrate_cells(
    backend: Backend,
    u: torch.Tensor,
    psi0: torch.Tensor,
    phases: Phases,
    n_sub: int,
    scheme: Scheme,
    boundary: Boundary | None,
    *,
    renormalise: bool,
) -> torch.Tensor:
    """ψ(T) from ψ₀ [B, D], without autograd, a cell at a time (an open-system `Problem`,
    `_contracts`): `boundary(k, state, decay, rerun)` at every cell boundary k = 0..n_t. With
    `renormalise` (damped phases), each cell's rows are renormalised to ψ₀'s norms, and `decay`
    is the cell's -ln(‖ψ̃_end‖²/‖ψ̃_start‖²) per row, float64, before that (None at k = 0, and
    without damping). `rerun` runs the cell just ended again for some rows from other states
    (`Steps.rows`), the same way. On the native engine, a `_hardware.Trajectories` callback
    runs inside it, every cell and boundary in one call (`_rust_hardware`)."""
    steps = Steps(backend, u, phases, n_sub, psi0.dtype, scheme)
    norms = row_norms(psi0)
    from cosmiq.emulator import _rust

    native = steps.fused and _rust.native(psi0)
    with torch.no_grad():
        if native and boundary is not None:
            from cosmiq.emulator import _rust_hardware

            jumps = _rust_hardware.trajectories(boundary)
            if jumps is not None:
                state = psi0.clone().contiguous()
                _rust_hardware.integrate(steps, state, norms if renormalise else None, jumps)
                return finish(state, norms)
        runner = backend.runner(psi0.clone())
        if native:
            state = runner.state.contiguous()

        def rerun(cell: int) -> Rerun:
            def again(rows: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, Any]:
                sub = steps.rows(rows, cell)
                if native:
                    x = x.contiguous()
                    _rust.forward_cell(sub, x, 0)
                else:
                    again_runner = backend.runner(x)
                    sub.cell(again_runner, 0)
                    x = again_runner.state
                own = norms.index_select(0, rows.to(norms.device))
                return x, _rescale(x, own) if renormalise else None

            return again

        if boundary is not None:
            boundary(0, state if native else runner.state, None, None)
        for cell in range(steps.n_cells):
            if native:
                _rust.forward_cell(steps, state, cell)
                decay = _rescale(state, norms) if renormalise else None
                if boundary is not None:
                    boundary(cell + 1, state, decay, rerun(cell))
                continue
            steps.cell(runner, cell)
            decay = _rescale(runner.state, norms) if renormalise else None
            if boundary is not None:
                boundary(cell + 1, runner.state, decay, rerun(cell))
        return finish(state if native else runner.state, norms)


def _rescale(x: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """x [R, D] scaled in place, row by row, to `norms` (float64, rows of norm 0 left alone):
    `renormalize`, with the sum of squares in float64 a piece of columns at a time (an open
    problem's per-cell renormalisation). Returns each row's norm decay since it last had
    `norms`, -ln(‖x‖²/norm²), float64, at least 0 (complex64's rounding can't make it
    negative)."""
    squares = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
    step = column_step(x.shape[0])
    for start in range(0, x.shape[-1], step):
        part = x[:, start : start + step]
        squares += (part.real.to(torch.float64) ** 2 + part.imag.to(torch.float64) ** 2).sum(1)
    now = squares.sqrt()
    scale = torch.where(now > 0, norms / torch.where(now > 0, now, 1.0), 1.0)
    x.mul_(scale.to(x.dtype)[:, None])
    decay: torch.Tensor = (2.0 * torch.log(scale)).clamp(min=0.0)
    return decay


def finish(state: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """A run's last step: in complex64, ψ(T) rescaled to ψ₀'s norms (`renormalize`)."""
    if state.dtype == torch.complex64:
        renormalize(state, norms)
    return state


@dataclass(frozen=True)
class Choice:
    """What the error control settled on: the run it keeps, and the pair its estimate is
    measured on."""

    n_sub: int
    error: float
    """The kept run's estimate: truncation (Richardson on its pair) plus rounding."""
    seconds: float
    state: torch.Tensor | None
    """ψ(T) at n_sub: the kept run, one of its pair. None when `capped`."""
    pair: tuple[int, int]
    """The (coarse, fine) n of the pair the estimate comes from."""
    meets: bool
    """False when no n_sub brings the estimate within tol (rounding grows with the steps)."""
    capped: bool = False
    """True when meeting tol needs more than the cap's substeps: n_sub is then the next run's
    n, which didn't run, and nothing is kept."""
    fine_at_one: bool = False
    """True when the kept run is a (1, 2) pair's fine run, reported with FINE_AT_ONE's margin."""


def rounding_rate(
    atoms: int, n_cells: int, dtype: torch.dtype, scheme: Scheme = STRANG, *, backend: str
) -> float:
    """The rounding term per substep of every cell: a run of n_sub substeps carries
    rounding_rate·n_sub (`_precision.rounding_error`, per rotation layer). Its κ is the
    scheme's for the arithmetic of `backend`, the name of the backend that runs:
    `PER_ATOM_ROUNDING` on `PER_ATOM_BACKENDS`, `ROUNDING` on `torch-kron`. Negligible in
    complex128 either way."""
    fourth = scheme.order == 4
    if backend in PER_ATOM_BACKENDS:
        kappa = PER_ATOM_ROUNDING_FOURTH if fourth else PER_ATOM_ROUNDING
    else:
        kappa = ROUNDING_FOURTH if fourth else ROUNDING
    return rounding_error(atoms, n_cells * scheme.stages, dtype, kappa)


def least_n(scheme: Scheme, dt: float, bound: tuple[float, float, float]) -> int:
    """The fewest substeps a pair's runs may have: τ·max(|Ω|, |Δᵢ|, reach·L) ≤ PROBE_ANGLE."""
    omega, delta, local = bound
    return max(1, math.ceil(dt * max(omega, delta, scheme.reach * local) / PROBE_ANGLE))


def guess(
    scheme: Scheme,
    *,
    dt: float,
    cells: int,
    atoms: int,
    bound: tuple[float, float, float],
    tol: float,
) -> int:
    """The a-priori guess at the fewest substeps that meet `tol`, from the truncation model
    CONSTANTS[p]·n_t·N·dt^(p+1)·max|Ω|²·L^(p-1)/n^p (L the largest local field), with the
    TRUNCATION_MARGIN. It chooses the order and where the probes start, nothing else."""
    p, (omega, _, local) = scheme.order, bound
    a = CONSTANTS[p] * cells * atoms * dt ** (p + 1) * omega**2 * local ** (p - 1)
    return max(1, math.ceil(math.pow(TRUNCATION_MARGIN[p] * a / tol, 1 / p)))


def pair_for(n: int, least: int) -> tuple[int, int]:
    """A fresh probe pair for a kept run of about n substeps: the coarse run at half of it,
    rounded up, but at least `least` and FEWEST, and the fine run at least n and REUSE times
    the coarse one. A kept run of 1 substep (when `least` allows it) is the coarse run of the
    pair (1, 2), for either order."""
    if n <= 1 and least <= 1:
        return 1, 2
    coarse = max((n + 1) // 2, least, FEWEST)
    return coarse, max(n, math.ceil(REUSE * coarse))


def control(
    *,
    run: Callable[[int], torch.Tensor],
    order: int,
    tol: float,
    rounding: float,
    start: int,
    least: int = 1,
    smallest: bool = False,
    cap: int | None = None,
    fine_at_one: float | None = None,
) -> Choice:
    """The run to keep and its estimate, from probe pairs (c, n) run on this very problem
    (`pair_for`): `run(n)` gives ψ(T) at n substeps of a method of order p = `order`.

    - **The estimate** of each run of a pair is Richardson's on it, r = n/c: the fine run's
      truncation is TRUNCATION_MARGIN[p]·max_b ‖ψ_c - ψ_n‖₂/(r^p - 1), the coarse run's r^p
      times that, and each adds `rounding`·(its n). A pair is trusted when the coarse run's
      own Richardson estimate (without the margin) is at most ASYMPTOTIC.
    - **Both runs of every pair** have at least `least` substeps (a substep's angle at most
      PROBE_ANGLE), and r is at least REUSE. A pair reports its fine run's estimate only when
      its coarse run has at least FEWEST substeps, and always its coarse run's.
    - **The kept run** is one of the trusted pair's reported runs that meets tol, the most
      accurate, or with `smallest` (a gradient run, whose backward pays for every step) the
      one with the fewest substeps.
    - **The first pair** is `pair_for(start)`, `start` the guessed n.
    - **A pair that misses tol** gives the next n: the fewest substeps whose truncation
      (falling as 1/n^p from the fine run's) plus rounding meets tol, or, when none does,
      the n with the smallest estimate, after which the control settles on the next trusted
      pair. Up to twice the fine run's n, the next pair reuses the fine run as its coarse one;
      beyond, a fresh pair at most GROWTH times it. An untrusted pair doubles n, reusing its
      fine run. When neither run of the settled pair meets tol, the one with the smaller
      estimate is kept, and `meets` is False.
    - **`cap`:** a run beyond `cap` substeps isn't started: the choice comes back `capped`.
    - **`fine_at_one`** (m, 0.2.0 C1-a; `FINE_AT_ONE` per order): when the trusted pair (1, 2)
      reports no run that meets tol (it reports only its coarse run), its fine run's estimate
      is m·‖ψ₁ - ψ₂‖/(2^p - 1) plus `rounding`·2; if that meets tol, the fine run is kept
      (`Choice.fine_at_one`). Otherwise, and with None, the control goes on as above, so a
      result whose coarse run met tol is unchanged, to the bit.

    Nothing is remembered between calls, so the answer depends only on the problem, `tol`,
    the method and the dtype."""
    began = time.perf_counter()
    p, margin = order, TRUNCATION_MARGIN[order]
    low, n = pair_for(max(1, start), least)
    if cap is not None and n > cap:
        return Choice(n, math.inf, 0.0, None, (low, n), False, capped=True)
    runs = {low: run(low), n: run(n)}
    settle = False
    while True:
        ratio = n / low
        gap = float(row_norms(runs[low] - runs[n]).max())
        trunc = margin * gap / (ratio**p - 1)
        estimates = {n: trunc + rounding * n, low: trunc * ratio**p + rounding * low}
        trusted = gap * ratio**p / (ratio**p - 1) <= ASYMPTOTIC
        reported = (low, n) if low >= FEWEST else (low,)
        meeting = [m for m in reported if estimates[m] <= tol]
        if trusted and meeting:
            kept = min(meeting) if smallest else min(meeting, key=estimates.__getitem__)
            return _kept(kept, estimates, runs, (low, n), True, began)
        if trusted and low == 1 and n == 2 and fine_at_one is not None:
            # The pair (1, 2), whose coarse run missed: its fine run, with FINE_AT_ONE's margin
            # (measured for (1, 2) only, so another pair at 1 doesn't take it).
            at_one = fine_at_one * gap / (ratio**p - 1) + rounding * n
            if at_one <= tol:
                return _kept(n, {n: at_one}, runs, (low, n), True, began, fine_at_one=True)
        if trusted:
            target, unreachable = _next(trunc, n, p, rounding, tol, max(2, least))
            if settle or (unreachable and target < math.ceil(REUSE * n)):
                # Settled, or more steps barely help: the better run of this pair.
                kept = min(reported, key=estimates.__getitem__)
                return _kept(kept, estimates, runs, (low, n), False, began)
            settle = unreachable or target < n  # the next trusted pair is the last
        else:
            target = 2 * n
        if n < target <= 2 * n:
            pair = (n, max(target, math.ceil(REUSE * n)))
        else:
            settle = settle and target <= GROWTH * n  # a capped step looks again
            pair = pair_for(min(target, GROWTH * n), least)
        if pair[1] > N_SUB_LIMIT:
            refuse("ENG_NSUB", tol=tol, n_sub=pair[1], estimate=estimates[n], at=n)
        if cap is not None and pair[1] > cap:
            seconds = time.perf_counter() - began
            return Choice(pair[1], estimates[n], seconds, None, pair, False, capped=True)
        fine = runs.pop(n) if pair[0] == n else None
        runs.clear()  # their memory, before the next runs
        low, n = pair
        runs[low] = run(low) if fine is None else fine
        runs[n] = run(n)


def _next(
    trunc: float, n: int, p: int, rounding: float, tol: float, least: int
) -> tuple[int, bool]:
    """The next fine run's n, from the fine run's truncation `trunc` at n substeps, falling as
    1/m^p, plus rounding·m: the fewest m (at least `least`) that meet tol, or, when none does,
    the m with the smallest estimate and True. At m = n this is the pair's own estimate, to the
    last bit, so a pair that misses tol never predicts its own n."""

    def total(m: int) -> float:
        return trunc * (n / m) ** p + rounding * m

    # total is convex in m: its minimum is near (p·a/rounding)^(1/(p+1)), a = trunc·n^p, and it
    # falls before.
    a = trunc * float(n) ** p
    if a > 0 and rounding > 0:
        low = math.floor((p * a / rounding) ** (1 / (p + 1)))
    elif a > 0:  # no rounding: it falls for ever, and this m meets tol
        low = math.ceil((a / tol) ** (1 / p))
    else:
        low = 1
    best = max(least, min((max(1, low), low + 1), key=total))
    if total(best) > tol:
        return best, True
    if total(least) <= tol:
        return least, False
    lo, hi = least, best  # total(lo) > tol >= total(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if total(mid) > tol else (lo, mid)
    return hi, False


def _kept(
    m: int,
    estimates: dict[int, float],
    runs: dict[int, torch.Tensor],
    pair: tuple[int, int],
    meets: bool,
    began: float,
    *,
    fine_at_one: bool = False,
) -> Choice:
    seconds = time.perf_counter() - began
    return Choice(m, estimates[m], seconds, runs[m], pair, meets, fine_at_one=fine_at_one)


def drive_bound(
    omega: torch.Tensor, detuning: torch.Tensor, local: float
) -> tuple[float, float, float]:
    """max|Ω|, max|Δᵢ| and the largest local field, rad/µs: what sets the probe's n."""
    with torch.no_grad():
        return (float(omega.abs().max()), float(detuning.abs().max()), local)
