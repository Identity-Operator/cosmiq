"""`noise="hardware"`'s record pass on the `rust` engine (`cosmiq._rs.hw_forward`): every cell,
the per-cell renormalisation, the jump clock, the quantum jumps and the loss measurements of a
chunk's trajectories natively, in one call (or a few).

The model and its order are `_split.integrate_cells` with `_split._rescale` and
`_hardware.Trajectories.boundary`, row by row; the engine's module docstring (rust/src/hw.rs)
gives them step by step. Only the draws stay here, exactly as the torch path makes them: each
trajectory's jumps stream is its own `torch.Generator`, its head is drawn when `Trajectories`
is made, and every jump takes the next `torch.rand(2)` of that stream (the channel uniform,
then the next threshold's). Those calls are made ahead, the same calls in the same order on
the same generator (nothing else draws from it), so each jump gets the values it gets on the
torch path, in the same order: the jumps placed at a cell's start, then the one at its end. A
trajectory that runs out stops where its jump is due (a boundary, or a cell's start), gets more
and resumes there. A pair drawn and never used only advances a stream that nothing reads
afterwards.

`Trajectories` ends as the torch path leaves it: its clock and thresholds, the jump counts,
the record's events in order, and `Record.deferred`.
"""

import torch

from cosmiq import _rs
from cosmiq.emulator._contracts import DEPHASING, EARLY_DEPHASING, EARLY_RELAXATION, RELAXATION
from cosmiq.emulator._hardware import Trajectories
from cosmiq.emulator._rust import _plan, opt, threads, view
from cosmiq.emulator._split import Steps

F64, I64 = torch.float64, torch.int64
PAIRS = 2
"""The (channel, threshold) pairs each trajectory brings to its first call; a trajectory that
needs more brings twice as many to the next."""


def trajectories(boundary: object) -> Trajectories | None:
    """The `Trajectories` whose `boundary` method this callback is, or None (another one)."""
    owner = getattr(boundary, "__self__", None)
    if isinstance(owner, Trajectories) and getattr(boundary, "__func__", None) is (
        Trajectories.boundary
    ):
        return owner
    return None


def _pairs(jumps: Trajectories, rows: list[int], count: int) -> torch.Tensor:
    """[R, count, 2] float64: the next `count` pairs of each row of `rows` (zeros elsewhere),
    each a `torch.rand(2)` of the row's stream as `_jumps` draws it, the threshold's uniform
    turned into -ln(u)."""
    out = torch.zeros(len(jumps.generators), count, 2, dtype=F64)
    if not rows or not count:
        return out
    for r in rows:
        generator = jumps.generators[r]
        out[r] = torch.stack([torch.rand(2, generator=generator, dtype=F64) for _ in range(count)])
    index = torch.tensor(rows)
    out[index, :, 1] = -torch.log(out[index, :, 1])
    return out


def integrate(
    steps: Steps, state: torch.Tensor, norms: torch.Tensor | None, jumps: Trajectories
) -> None:
    """Every cell of `steps` on state [R, D] (complex128, contiguous, CPU) in place, with the
    boundaries' events of `jumps`; with `norms` (damped phases), each cell's rows rescaled to
    them and the clock run (the module docstring)."""
    rows, atoms, cells = int(state.shape[0]), jumps.atoms, steps.n_cells
    _, args = _plan(steps)
    rates = None if jumps.rates is None else (jumps.rates.relaxation, jumps.rates.dephasing)
    loss = torch.where(jumps.lost, jumps.loss_cell, -1).to(I64).contiguous()
    measure = jumps.measure.to(F64).contiguous()
    at, begun = torch.zeros(rows, dtype=I64), torch.zeros(rows, dtype=I64)
    used, counts, deferred = (torch.zeros(rows, dtype=I64) for _ in range(3))
    count = PAIRS if rates is not None else 0
    pairs = _pairs(jumps, list(range(rows)), count)
    while True:
        events = torch.zeros(rows, count + atoms, 3, dtype=I64)
        threads()
        _rs.hw_forward(
            view(state),
            *args,
            opt(norms),
            view(jumps.clock),
            view(jumps.threshold),
            view(pairs),
            count,
            view(loss),
            view(measure),
            rates,
            jumps.reach,
            view(used),
            view(at),
            view(begun),
            view(events),
            view(counts),
            view(deferred),
        )
        _absorb(jumps, events, counts)
        if jumps.record is not None and bool(deferred.any()):
            jumps.record.deferred = True
        stopped = (at <= cells).nonzero().flatten().tolist()
        if not stopped:
            return
        count *= 2
        pairs = _pairs(jumps, stopped, count)


def _absorb(jumps: Trajectories, events: torch.Tensor, counts: torch.Tensor) -> None:
    """A call's events into the counts and, when recording, the record, row by row in order."""
    for r, n in enumerate(counts.tolist()):
        if not n:
            continue
        mine = [(k, a, kind) for k, a, kind in events[r, :n].tolist()]
        jumps.relaxations += sum(kind in (RELAXATION, EARLY_RELAXATION) for _, _, kind in mine)
        jumps.dephasings += sum(kind in (DEPHASING, EARLY_DEPHASING) for _, _, kind in mine)
        if jumps.record is not None:
            jumps.record.events[r].extend(mine)
