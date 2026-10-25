"""`split` (WP2, agent A; plan §3): the Strang split step, its torch implementations, and its
error control.

For a cell with n_sub substeps, τ = dt/n_sub:

    U_cell ≈ [e^{-iVτ/2}·(⊗ᵢ uᵢ)·e^{-iVτ/2}]^n_sub,   uᵢ = exp(-i·hᵢ·τ)

Neighbouring half-steps merge, within a cell and across cells (V is the same for every cell),
so a run is one flat sequence of n_t·n_sub steps: e^{-iVτ/2}, then for every step j its
rotation layer followed by e^{-iVτ}, except the last, which ends with e^{-iVτ/2}.

Error control (plan §3, audit M2): the error estimate is (4/3)·max_b ‖ψ_n - ψ_2n‖₂ at the end
of the run. One pair at a probe n, in the asymptotic range, gives the smallest n_sub that
meets `tol` (the estimate falls as 1/n²). The probe runs on every call and nothing is
cached, so a result is a function of the problem and the options alone, whatever ran
before. It costs 3 runs at the probe's n: a few percent of a long run, about 3x on a run so
short that the probe is the answer (its state is then reused).
"""

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch

from cosmiq._errors import FormatError
from cosmiq.emulator import _kron
from cosmiq.emulator._hamiltonian import phase_factor
from cosmiq.emulator._precision import rounding_error, row_norms

BLOCK = 32
"""Cells whose factors are built in one batched op."""
PROBE_ANGLE = 1.0
"""The probe's n keeps max(|Ω|, |Δᵢ|, the largest local field)·τ at or below this."""
ASYMPTOTIC = 0.05
"""A probe pair whose estimate is above this isn't trusted to extrapolate; n grows 4x."""
N_SUB_LIMIT = 1 << 20


@dataclass(frozen=True)
class Phases:
    """The interaction phases for one τ: e^{-iVτ/2} and e^{-iVτ}, [P, D]."""

    half: torch.Tensor
    full: torch.Tensor

    @classmethod
    def build(cls, v: torch.Tensor, tau: float, dtype: torch.dtype) -> "Phases":
        return cls(phase_factor(v, tau / 2, dtype), phase_factor(v, tau, dtype))

    def conj(self) -> "Phases":
        return Phases(self.half.conj_physical(), self.full.conj_physical())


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
    """The backward sweep's pair [B, 2, D] (ψ, λ), stepped back through inverse layers."""

    @property
    @abstractmethod
    def state(self) -> torch.Tensor:
        """The current pair."""

    @abstractmethod
    def back(self, op: object, acc: object | None) -> None:
        """state ← layer⁻¹ · state; first, with `acc`, adds the layer's reductions to it."""


class Backend(ABC):
    """One way to apply a cell's rotation layer ⊗ᵢ uᵢ, and its inverse with the adjoint's
    reductions. `ops` and `inverse_ops` turn a block of cells' u [B, c, N, 2, 2] (complex128)
    into one operand per cell."""

    name = ""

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
    def new_acc(self, batch: int, atoms: int, device: torch.device) -> object:
        """An empty accumulator for one cell's reductions."""

    @abstractmethod
    def traces(self, acc: object) -> torch.Tensor:
        """Gᵢ = Σ Tr_{≠i}(λ·ψ^H) over the accumulated layers, [B, N, 2, 2] complex128."""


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


def _ref_coeffs(u: torch.Tensor, dtype: torch.dtype, lead: int) -> list[object]:
    """Per cell, per atom: uᵢ's columns as [B, (1,)*lead, 1, 2, 1] factors."""
    shape = (u.shape[0], u.shape[1], u.shape[2], *[1] * lead, 1, 2, 2, 1)
    cast = u.to(dtype).reshape(shape)
    return [
        [(cast[:, c, i, ..., 0, :], cast[:, c, i, ..., 1, :]) for i in range(u.shape[2])]
        for c in range(u.shape[1])
    ]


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
                view = _atom_view(self.layers.state, self.atoms, i).to(torch.complex128)
                # Gᵢ[j, k] = Σ_{a,m} λ[a, j, m]·conj(ψ[a, k, m])
                _tensor(acc)[:, i] += (view[:, 1] @ view[:, 0].mH).sum(1)
        self.layers.apply(_pairs(op))


class RefBackend(Backend):
    """`torch-ref`: one broadcast multiply-add per atom. Simple; `ref_rotate` is the same
    layer written out of place, which plain autograd differentiates."""

    name = "torch-ref"

    def __init__(self, atoms: int) -> None:
        self.atoms = atoms

    def ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        return _ref_coeffs(u, dtype, 0)

    def inverse_ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        return _ref_coeffs(u.mH.resolve_conj(), dtype, 1)

    def runner(self, state: torch.Tensor) -> Runner:
        return _RefRunner(state, self.atoms)

    def back_runner(self, pair: torch.Tensor) -> BackRunner:
        return _RefBackRunner(pair, self.atoms)

    def new_acc(self, batch: int, atoms: int, device: torch.device) -> object:
        return torch.zeros(batch, atoms, 2, 2, dtype=torch.complex128, device=device)

    def traces(self, acc: object) -> torch.Tensor:
        return _tensor(acc)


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

    def ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        mats = [m.to(dtype) for m in _kron.kron_factors(u, self.plan)]
        return [[m[:, c] for m in mats] for c in range(u.shape[1])]

    def inverse_ops(self, u: torch.Tensor, dtype: torch.dtype) -> list[object]:
        # [c, 2B, K, K]: each cell's inverses, repeated for ψ and λ, contiguous per cell.
        mats = []
        for m in _kron.kron_factors(u.mH.resolve_conj(), self.plan):
            k = m.shape[-1]
            pair = m.to(dtype).transpose(0, 1).unsqueeze(2).expand(-1, -1, 2, -1, -1)
            mats.append(pair.reshape(u.shape[1], -1, k, k))
        return [[m[c] for m in mats] for c in range(u.shape[1])]

    def runner(self, state: torch.Tensor) -> Runner:
        return _KronRunner(state, self.plan)

    def back_runner(self, pair: torch.Tensor) -> BackRunner:
        return _KronBackRunner(pair, self.plan)

    def new_acc(self, batch: int, atoms: int, device: torch.device) -> object:
        return [
            torch.zeros(batch, 1 << k, 1 << k, dtype=torch.complex128, device=device)
            for _, k in self.plan
        ]

    def traces(self, acc: object) -> torch.Tensor:
        return _kron.atom_traces(_tensors(acc), self.plan)


def _tensor(op: object) -> torch.Tensor:
    return cast(torch.Tensor, op)


def _tensors(op: object) -> list[torch.Tensor]:
    return cast(list[torch.Tensor], op)


def _pairs(op: object) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return cast(list[tuple[torch.Tensor, torch.Tensor]], op)


class Steps:
    """A run as its flat sequence of steps, with each cell's operands built a block at a
    time (forward, or inverse for the backward sweep)."""

    def __init__(
        self, backend: Backend, u: torch.Tensor, phases: Phases, n_sub: int, dtype: torch.dtype
    ) -> None:
        self.backend, self.u, self.phases, self.n_sub, self.dtype = backend, u, phases, n_sub, dtype
        self.n_cells = int(u.shape[1])
        self.count = self.n_cells * n_sub
        self._blocks: dict[bool, tuple[int, list[object]]] = {}

    def op(self, cell: int, *, inverse: bool = False) -> object:
        """Cell `cell`'s operand; the last block built is kept, one forward and one inverse."""
        block = cell // BLOCK
        if inverse not in self._blocks or self._blocks[inverse][0] != block:
            u = self.u[:, block * BLOCK : (block + 1) * BLOCK]
            make = self.backend.inverse_ops if inverse else self.backend.ops
            self._blocks[inverse] = (block, make(u, self.dtype))
        return self._blocks[inverse][1][cell % BLOCK]

    def forward(
        self,
        x: torch.Tensor,
        start: int,
        stop: int,
        keep: Callable[[int, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        """Steps [start, stop) on x, which the caller hands over (it's overwritten). Step 0
        starts with e^{-iVτ/2}. `keep(j, state)` sees the state after each step."""
        runner = self.backend.runner(x)
        half, full, last = self.phases.half, self.phases.full, self.count - 1
        j = start
        while j < stop:
            cell = j // self.n_sub
            op, end = self.op(cell), min(stop, (cell + 1) * self.n_sub)
            while j < end:
                runner.step(op, half if j == 0 else None, half if j == last else full)
                if keep is not None:
                    keep(j, runner.state)
                j += 1
        return runner.state


def integrate(
    backend: Backend,
    u: torch.Tensor,
    psi0: torch.Tensor,
    phases: Phases,
    n_sub: int,
) -> torch.Tensor:
    """ψ(T) from ψ₀ [B, D], without autograd."""
    steps = Steps(backend, u, phases, n_sub, psi0.dtype)
    with torch.no_grad():
        return steps.forward(psi0.clone(), 0, steps.count)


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


def rounding_rate(atoms: int, n_cells: int, dtype: torch.dtype) -> float:
    """The rounding term per substep of every cell: a run of n_sub substeps carries
    rounding_rate·n_sub (`_precision.rounding_error`)."""
    return rounding_error(atoms, n_cells, dtype)


def choose_n_sub(
    *,
    bound: tuple[float, float, float],
    dt: float,
    tol: float,
    rounding: float,
    run: Callable[[int], torch.Tensor],
) -> Choice:
    """The smallest n_sub whose estimate, truncation a/n² plus rounding·n, meets `tol`, from a
    probe pair run on this very problem; or, when none does, the n_sub with the smallest
    estimate. `run(n)` gives ψ(T) at n substeps; `bound` is max|Ω|, max|Δᵢ| and the largest
    local field (rad/µs). Nothing is remembered between calls, so the answer depends only on
    the problem, `tol` and the dtype."""
    start = time.perf_counter()
    n = max(1, math.ceil(dt * max(bound) / PROBE_ANGLE))
    while True:
        coarse, fine = run(n), run(2 * n)
        error = 4.0 / 3.0 * float(row_norms(coarse - fine).max())
        best = max(1, math.ceil(n * math.sqrt(error / tol)))
        if error <= ASYMPTOTIC or best <= n or 4 * n > N_SUB_LIMIT:
            break
        n *= 4
    a = error * n**2

    def total(m: int) -> float:
        return a / m**2 + rounding * m

    # total is convex in n: its minimum is near (2a/rounding)^(1/3), and it falls before it.
    low = math.floor((2 * a / rounding) ** (1 / 3)) if a > 0 else 1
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
    state = coarse if best == n else fine if best == 2 * n else None
    seconds = time.perf_counter() - start
    return Choice(best, total(best), seconds, state, n, meets)


def drive_bound(
    omega: torch.Tensor, detuning: torch.Tensor, local: float
) -> tuple[float, float, float]:
    """max|Ω|, max|Δᵢ| and the largest local field, rad/µs: what sets the probe's n."""
    with torch.no_grad():
        return (float(omega.abs().max()), float(detuning.abs().max()), local)
