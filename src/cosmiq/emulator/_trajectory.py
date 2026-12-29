"""`gradient="trajectory"` (Stage 6a, contracts §A2, experimental): gradients through
`noise="hardware"`'s quantum jumps and losses, by a pathwise term within each trajectory's
jump record and a score-function term over the records.

**The record pass** is the unchanged 5a forward, without autograd: the callback
(`_hardware.Trajectories`) writes each row's events into `Problem.record` (`_contracts.Record`):
per jump (boundary, atom, channel, and whether it's placed at its cell's start or end), per
loss measurement (boundary, atom, outcome).

**The replay** (`replay`) evolves the same rows again, with autograd, each cell checkpointed
(`_Cell`: run without a graph, recomputed with one in the backward pass): the same n_sub,
scheme, backend and dtype as the record pass, H_eff's
damping on the phases, every row renormalised at the end of every cell (differentiably), and
the recorded events applied at their recorded boundaries, ignoring the thresholds, so the replay
can't diverge from the record. A cell with jumps placed at its start runs first from the state
it starts from (for its decay), then, after each such jump, again from the jumped state, as
the record pass ran it. Along the way it accumulates each row's log p(record),
differentiably, with c the clock at the cell's start (the sum of the norm decays
-ln‖ψ̃_end‖² since the last jump: it resets after each, as the threshold does) and λ the cell's
own decay from that start:

- the clock: log(e^{-c} - e^{-(c + λ/2)}) for a jump placed at the cell's start;
  log(e^{-(c + λ/2)} - e^{-(c + λ)}) for one at its end, or log(e^{-c} - e^{-(c + λ)}) when the
  cell's start had nothing in r (no jump can be placed there); -Λ_end for the tail after the
  last one;
- the channel and atom: log(Γ_c·⟨nᵢ⟩ / Σ_{c,j} Γ_c·⟨nⱼ⟩) in the state the jump is applied to,
  Γ_c the channel's rate;
- each loss measurement's Born probability: log⟨nᵢ⟩ (read r) or log(1 - ⟨nᵢ⟩).

**The estimator** (`surrogate`, the front end's): per trajectory k of a batch row,

    O_k + (O_k - b_k).detach()·(log p_k - log p_k.detach())

whose value is O_k and whose gradient adds the score term; b_k is the leave-one-out mean of the
row's other trajectories' O.

A record with a deferred jump (due, with nothing in r: the jump waits) is refused: its
probability isn't the replay's. Durations and dt aren't differentiable (the cell grid is fixed).
"""

from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any, cast

import torch

from cosmiq._errors import STRICT, Accepted, FormatError, Gate, refuse
from cosmiq.emulator import _density, _kron, _split
from cosmiq.emulator._contracts import (
    DEPHASING,
    EARLY,
    JUMPS,
    MEASURED_R,
    RELAXATION,
    EngineInfo,
    EngineOptions,
    Problem,
    Record,
)
from cosmiq.emulator._dense import initial_state
from cosmiq.emulator._hamiltonian import interaction_diagonal, occupation_diagonal

MAX_ATOMS = 6
"""The most atoms `gradient="trajectory"` takes: the largest N at which every exit A4.5 case
(T2, loss and both, K = 4,096) passes against the density method's gradients. On 8 Nov 2026
every case passed at N = 4 and 6, and T2 alone at 8; with loss, N = 8 and 10 haven't run (the
density reference's K gradient rows take hours there), so they aren't claimed."""
TRAJECTORIES = 4096
"""K by default under `gradient="trajectory"` (plan v4)."""
F64 = torch.float64
NOTE = "experimental: trajectory gradient"
"""The report's notice (contracts §A2)."""

Events = dict[int, list[tuple[int, int, int]]]
"""Boundary k → (row, atom, kind), in the record's order."""


def check_options(options: EngineOptions, gate: Gate = STRICT) -> None:
    """FormatError for the options `gradient="trajectory"` doesn't take: order 4 (the record
    pass and the replay are tested at Strang only) and complex64 (tested on CPU only, in
    complex128; a `gate.hit`, 6c-2: the emulator's construction records it under
    `unverified=`, and the engine's `Accepted` lets it through only for such an emulator's
    calls)."""
    if options.gradient != "trajectory":
        return
    if options.order == 4:
        refuse("TRAJ_ORDER4")
    if options.precision == "single":
        gate.hit("TRAJ_C64")


def check(problem: Problem, gate: Accepted = STRICT) -> None:
    """FormatError unless an open problem with inputs that require grad, on split and torch
    (`_engine._check_open` refuses the rest), can take the trajectory gradient: N ≤
    `MAX_ATOMS` (unless `gate` accepts TRAJ_SIZE, 6c-2 and its follow-up), with its record."""
    if problem.n_atoms > MAX_ATOMS:
        gate.hit("TRAJ_SIZE", limit=MAX_ATOMS, what="problem", atoms=problem.n_atoms)
    if problem.record is None:
        raise FormatError(
            "gradient='trajectory' needs the problem's Record, which its callback fills (the"
            " front end gives one under noise='hardware')"
        )


def replay(problem: Problem, info: EngineInfo) -> tuple[torch.Tensor, torch.Tensor]:
    """(ψ(T) [B, D], log p(record) [B] float64) of the record pass `info` reports, with
    autograd (the module docstring)."""
    record = cast(Record, problem.record)  # `check` checked it
    scheme = _split.STRANG  # the record pass's, always (`_engine._order`)
    n_sub = int(info.n_sub or 1)
    dtype = torch.complex128 if info.dtype == "complex128" else torch.complex64
    atoms = problem.n_atoms
    backend: _split.Backend = (
        _split.RefBackend(atoms) if info.backend == "torch-ref" else _split.KronBackend(atoms)
    )
    tau = problem.dt / n_sub
    with torch.no_grad():
        v = interaction_diagonal(problem.positions, problem.c6)
        damping = None if problem.damping is None else occupation_diagonal(problem.damping)
        phases = _split.Phases.build(v, tau, dtype, scheme, damping)
    # the record pass's uᵢ, from the same closed form (`rust` builds them natively)
    native = info.backend == "rust"
    u = _split.tracked_scheme_u(
        problem.omega, problem.phase, problem.detuning, tau, scheme, native=native
    )
    replayed = _Replay(backend, scheme, phases, n_sub, _events(record), record)
    x = initial_state(problem, dtype)
    lam = torch.zeros(problem.batch_size, dtype=F64, device=x.device)
    score = torch.zeros_like(lam)
    for cell in range(problem.n_cells):
        x, lam, logp = _Cell.apply(x, u[:, :, cell], lam, replayed, cell)
        score = score + logp
    return x, score - lam  # the tail: no jump since the last one


def surrogate(value: torch.Tensor, score: torch.Tensor, batch: int, k: int) -> torch.Tensor:
    """O + (O - b).detach()·(log p - log p.detach()) per trajectory, for `value` [B·K, ...]
    (trajectory k of row b at b·K + k) and `score` [B·K]: b the leave-one-out mean of the
    row's other trajectories (0 with one trajectory). Its value is `value`'s."""
    flat = value.reshape(batch, k, -1)
    others = (flat.sum(1, keepdim=True) - flat) / (k - 1) if k > 1 else torch.zeros_like(flat)
    term = (score - score.detach()).reshape(batch, k, 1).to(value.dtype)
    out = flat + (flat - others).detach() * term
    return out.reshape(value.shape)


def boundaries(record: Record) -> list[tuple[int, int, int]]:
    """Per boundary with events, (its events, the most rows the replay moves at once there, its
    jumps placed at the next cell's start): what `_memory.trajectory` sizes a boundary's events
    by. The rows moved at once are one (atom, kind) group's, as `_apply` moves them; each jump
    at a cell's start runs that row's cell again."""
    groups = Counter((k, atom, kind) for events in record.events for k, atom, kind in events)
    totals: Counter[int] = Counter()
    early: Counter[int] = Counter()
    largest: dict[int, int] = {}
    for (k, _, kind), rows in groups.items():
        totals[k] += rows
        early[k] += rows if kind in EARLY else 0
        largest[k] = max(largest.get(k, 0), rows)
    return [(totals[k], largest[k], early[k]) for k in sorted(totals)]


def _events(record: Record) -> Events:
    out: Events = defaultdict(list)
    for row, events in enumerate(record.events):
        for k, atom, kind in events:
            out[k].append((row, atom, kind))
    return out


class _Cell(torch.autograd.Function):
    """One replayed cell, checkpointed: (x, Λ, log p) = `_Replay.cell` run without a graph, and
    run again with one from the same inputs in the backward pass, whose vector-Jacobian
    product it returns (`torch.utils.checkpoint`'s recomputation, without its per-tensor
    hooks). Under a second-order gradient (create_graph) the backward's vector-Jacobian product
    is built with a graph, from the cotangents as `grad_outputs`, so a second order runs where
    the cell is twice differentiable (through ψ₀; uᵢ's closed form is differentiable once), as
    it did under `torch.utils.checkpoint`."""

    @staticmethod
    def forward(  # type: ignore[override,unused-ignore]
        ctx: Any,
        x: torch.Tensor,
        u: torch.Tensor,
        lam: torch.Tensor,
        replayed: "_Replay",
        cell: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(x, u, lam)
        ctx.replayed, ctx.cell = replayed, cell
        return replayed.cell(x, u, lam, cell)

    @staticmethod
    def backward(  # type: ignore[override,unused-ignore]
        ctx: Any, *grads: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        saved = ctx.saved_tensors
        inputs = [t for t in saved if t.requires_grad]
        second = torch.is_grad_enabled()  # autograd enables it in a backward under create_graph
        with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]
            outs = ctx.replayed.cell(*saved, ctx.cell)
            if second:
                # The cotangents as grad_outputs: the sum below would differentiate through
                # them too, and their graph reaches back through this cell's own node, which
                # re-enters the earlier cells' backward one inside another.
                pairs = [(o, g) for o, g in zip(outs, grads, strict=True) if o.requires_grad]
                found = list(
                    torch.autograd.grad(
                        [o for o, _ in pairs],
                        inputs,
                        grad_outputs=[g for _, g in pairs],
                        allow_unused=True,
                        create_graph=True,
                    )
                )
                return _Cell._placed(found, saved)
            # Re Σ conj(g)·o has g for o's cotangent, as in `_split._Rebuilt` (no grad_outputs:
            # their first call imports sympy). Some input needs grad, or this backward wouldn't
            # run, and the cell's state depends on x and u, so its output needs grad too.
            loss = torch.stack(
                [
                    ((o * g.conj()).real if o.is_complex() else o * g).sum()
                    for o, g in zip(outs, grads, strict=True)
                    if o.requires_grad
                ]
            ).sum()
        found = list(torch.autograd.grad(loss, inputs, allow_unused=True))
        return _Cell._placed(found, saved)

    @staticmethod
    def _placed(
        found: list[torch.Tensor], saved: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor | None, ...]:
        """The gradients of the inputs that need one, in the inputs' places (None elsewhere),
        then None for `replayed` and `cell`."""
        found.reverse()
        out = [found.pop() if t.requires_grad else None for t in saved]
        return *out, None, None


class _Replay:
    """The replay's cells (`replay`): one cell, then its boundary's events, out of place."""

    def __init__(
        self,
        backend: _split.Backend,
        scheme: _split.Scheme,
        phases: _split.Phases,
        n_sub: int,
        events: Events,
        record: Record,
    ) -> None:
        self.backend, self.scheme, self.events, self.record = backend, scheme, events, record
        weights = scheme.rotation_weights
        self.weight = [weights.index(b) for b in scheme.rotations]
        self.post = [phases[c] for c in (*scheme.phases[1:-1], scheme.merged)]
        self.start, self.end = phases[scheme.phases[0]], phases[scheme.phases[-1]]
        self.per_cell = n_sub * scheme.stages

    def cell(
        self, x: torch.Tensor, u: torch.Tensor, lam: torch.Tensor, cell: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cell `cell` from x [B, D] (norm 1) with u [W, B, N, 2, 2]: its jumps placed at its
        start, round by round (each row's next one, then the cell again from the jumped
        state), then boundary cell + 1: (x, Λ, the cell's log p terms)."""
        y, decay = self._run(x, u)
        logp = torch.zeros_like(lam)
        early = [(r, a, EARLY[kind]) for r, a, kind in self.events.get(cell, []) if kind in EARLY]
        while early:
            now: list[tuple[int, int, int]] = []
            rest: list[tuple[int, int, int]] = []
            seen: set[int] = set()
            for event in early:
                (rest if event[0] in seen else now).append(event)
                seen.add(event[0])
            rows = torch.tensor([r for r, _, _ in now], device=x.device)
            half = decay.index_select(0, rows) / 2
            clock = -lam.index_select(0, rows) + torch.log(-torch.expm1(-half))
            logp = logp.index_add(0, rows, clock + self._choice(now, x))
            x = _apply(x, now)
            lam = lam.index_fill(0, rows, 0.0)
            again, decays = self._run(x.index_select(0, rows), u, rows)
            y, decay = y.index_copy(0, rows, again), decay.index_copy(0, rows, decays)
            early = rest
        before, lam = lam, lam + decay
        events = self.events.get(cell + 1, [])
        jumps = [(r, a, kind) for r, a, kind in events if kind in (RELAXATION, DEPHASING)]
        if jumps:
            y, lam, logp = self._jump(jumps, y, x, before, decay, lam, logp)
        measured = sorted({a for _, a, kind in events if kind not in JUMPS})
        for atom in measured:
            outcomes = [(r, kind) for r, a, kind in events if a == atom and kind not in JUMPS]
            y, logp = self._measure(atom, outcomes, y, logp)
        return y, lam, logp

    def _run(
        self, x: torch.Tensor, u: torch.Tensor, rows: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The cell's steps on x (rows `rows` of the batch, or all of them), then the
        renormalisation: (x, the decay -ln‖ψ̃_end‖²)."""
        start, end, post = self.start, self.end, self.post
        if rows is not None:
            u = u.index_select(1, rows)

            def pick(a: torch.Tensor) -> torch.Tensor:
                return a if a.shape[0] == 1 else a.index_select(0, rows)

            start, end, post = pick(start), pick(end), [pick(p) for p in post]
        layers = [self._rotation(u[w]) for w in range(u.shape[0])]
        stages = self.scheme.stages
        x = x * start
        for j in range(self.per_cell):
            stage = j % stages
            x = layers[self.weight[stage]](x)
            x = x * (end if j == self.per_cell - 1 else post[stage])
        squares = _squares(x)
        return x * squares.rsqrt().to(x.real.dtype)[:, None], -torch.log(squares)

    def _choice(self, jumps: list[tuple[int, int, int]], x: torch.Tensor) -> torch.Tensor:
        """The channel's and atom's log p of each jump (row, atom, kind) in its row of x, the
        state it's applied to."""
        record = self.record
        rows = torch.tensor([r for r, _, _ in jumps], device=x.device)
        atom = torch.tensor([a for _, a, _ in jumps], device=x.device)
        rate = torch.tensor(
            [record.relaxation if kind == RELAXATION else record.dephasing for *_, kind in jumps],
            dtype=F64,
            device=x.device,
        )
        n = _marginals(x.index_select(0, rows))
        chosen = n.gather(1, atom[:, None])[:, 0]
        total = (record.relaxation + record.dephasing) * n.sum(1)
        out: torch.Tensor = torch.log(rate * chosen) - torch.log(total)
        return out

    def _jump(
        self,
        jumps: list[tuple[int, int, int]],
        x: torch.Tensor,
        start: torch.Tensor,
        before: torch.Tensor,
        decay: torch.Tensor,
        lam: torch.Tensor,
        logp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The jump at the cell's end in each of its rows (at most one a row and boundary),
        `start` the state the cell (last) ran from: the clock's and the choice's log p, then the
        jump and the renormalisation; Λ resets."""
        rows = torch.tensor([r for r, _, _ in jumps], device=x.device)
        gap = decay.index_select(0, rows)
        # the clock's interval: its second half, or the whole cell when its start has
        # nothing in r; a where() over the gaps, both finite, keeps the gradient finite
        able = _marginals(start.index_select(0, rows)).sum(1) > 0
        width = torch.where(able, gap / 2, gap)
        clock = -(before.index_select(0, rows) + gap - width) + torch.log(-torch.expm1(-width))
        logp = logp.index_add(0, rows, clock + self._choice(jumps, x))
        x = _apply(x, [(r, a, kind) for r, a, kind in jumps])
        return x, lam.index_fill(0, rows, 0.0), logp

    def _measure(
        self, atom: int, outcomes: list[tuple[int, int]], x: torch.Tensor, logp: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Atom `atom` measured in each of its rows: the Born log p of the recorded outcome,
        then the projection onto g (from r: |g⟩⟨r|) and the renormalisation."""
        rows = torch.tensor([r for r, _ in outcomes], device=x.device)
        up = torch.tensor([kind == MEASURED_R for _, kind in outcomes], device=x.device)
        n = _marginals(x.index_select(0, rows))[:, atom]
        # The log of the outcome's own probability: a where() over both logs would carry the
        # other's infinite gradient (an atom in g, measured g) as NaN.
        logp = logp.index_add(0, rows, torch.log(torch.where(up, n, 1 - n)))
        return _apply(x, [(r, atom, kind) for r, kind in outcomes]), logp

    def _rotation(self, u: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """The layer ⊗uᵢ out of place, for u [B, N, 2, 2]."""
        backend = self.backend
        dtype = self.start.dtype
        if isinstance(backend, _split.KronBackend):
            plan = backend.plan
            mats = [m.to(dtype) for m in _kron.kron_factors(u, plan)]
            return lambda x: _density.kron_rotate(x, mats, plan)
        return lambda x: _split.ref_rotate(x, u.to(dtype))


def _squares(x: torch.Tensor) -> torch.Tensor:
    """‖x‖² of every row, float64."""
    total: torch.Tensor = (x.real.to(F64) ** 2 + x.imag.to(F64) ** 2).sum(1)
    return total


def _marginals(x: torch.Tensor) -> torch.Tensor:
    """[M, N] float64: ⟨nᵢ⟩ of every row of [M, D], over the row's own norm."""
    p = x.real.to(F64) ** 2 + x.imag.to(F64) ** 2
    rows, size = p.shape
    atoms = size.bit_length() - 1
    n = torch.stack([p.view(rows, 1 << i, 2, -1)[:, :, 1, :].sum((1, 2)) for i in range(atoms)], 1)
    marginals: torch.Tensor = n / p.sum(1)[:, None]
    return marginals


def _apply(x: torch.Tensor, events: list[tuple[int, int, int]]) -> torch.Tensor:
    """x [B, D] with each event (row, atom, kind) applied to its row and the row renormalised:
    relaxation and a measured r move the r half to g, dephasing keeps the r half, a measured g
    keeps the g half. A row has at most one event in `events`. Out of place, a group of rows
    with the same (atom, kind) at a time."""
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row, atom, kind in events:
        groups[(atom, kind)].append(row)
    for (atom, kind), rows in groups.items():
        index = torch.tensor(rows, device=x.device)
        view = x.index_select(0, index).reshape(len(rows), 1 << atom, 2, -1)
        g, r = view[:, :, 0], view[:, :, 1]
        zero = torch.zeros_like(g)
        if kind == DEPHASING:
            halves = (zero, r)
        elif kind in (RELAXATION, MEASURED_R):
            halves = (r, zero)
        else:
            halves = (g, zero)
        picked = torch.stack(halves, 2).reshape(len(rows), -1)
        picked = picked * _squares(picked).rsqrt().to(picked.real.dtype)[:, None]
        x = x.index_copy(0, index, picked)
    return x


def mark(state: torch.Tensor, info: EngineInfo) -> torch.Tensor:
    """`state`, whose backward pass records `gradient_mode = "trajectory"`."""
    return _density.mark(state, info, "trajectory")
