"""`noise="hardware"` in the front end (Stage 5a, contracts §A2-A4, D53, D57): the model's T2,
ramp filter and mid-sequence loss turned into what the engine takes (`Problem.damping`,
`Problem.boundary`, Ω = 0 from a cell on), with every draw on the trajectory's own stream.

**T2, quantum jumps.** Per atom i, relaxation L₁ = √Γ₁·|g⟩⟨r|ᵢ (Γ₁ = 1/T1) and dephasing
L₂ = √(2Γ₂)·nᵢ (Γ₂ = `coherence.dephasing_rate`, 1/T2: the g-r coherence decays at Γ₂,
Pulser's convention), so Σ L†L = Σᵢ (Γ₁ + 2Γ₂)·nᵢ,
diagonal. Each trajectory evolves under H_eff = H - (i/2)·Σᵢ (Γ₁ + 2Γ₂)·nᵢ (the engine's damping)
and is renormalised at the end of every cell. Its jump clock, in float64, adds the cell's own norm
decay, -ln(‖ψ̃_end‖²/‖ψ̃_start‖²) (contracts §A9: the integral of Σᵢ (Γ₁ + 2Γ₂)·⟨nᵢ⟩ over the
cell, which the engine measures as it renormalises). When it
reaches the threshold E = -ln(u), a jump is applied at the end of that cell: (channel, atom) with
probabilities ∝ (Γ₁·⟨nᵢ⟩, 2Γ₂·⟨nᵢ⟩) at that moment, from a second uniform; then the state is
renormalised, the clock set to 0 and a new E drawn. That's first order in the cell: a jump lands
at the end of the cell in which the clock passes E (on average about dt/2 late). At most one
jump per cell and trajectory: the clock's overshoot past E is dropped and it restarts at the end
of the cell, so a further jump due in the same cell isn't lost but delayed, which lowers the
jump rate λ by about λ·dt/2 relative (first order too).

**The ramp filter** (`ramp_filter`): the global amplitude through a first-order low-pass, at
cell resolution.

**Loss during the sequence.** The atoms the existing T0 draw loses (the trajectory's first
shot's loss uniforms, as `_sampling` reads them) are lost at a uniform time in [0, T]: at the end
of the cell holding it, the atom is measured (Born probabilities from the normalised state),
put in g (|g⟩⟨r|ᵢ when it read r), the state renormalised, and its drive is 0 from the next cell
on. It reads as lost; shots of one trajectory share it.

**The jumps stream** of trajectory k of row b is `child_seed(root, b, k, "jumps")`, laid out
as `JUMPS_LAYOUT`. The head (2N + 1 uniforms) is drawn whenever T2 or the loss is on, so
switching either off moves none of the other's draws, and no other stream moves.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from cosmiq.emulator._contracts import (
    DEPHASING,
    MEASURED_G,
    MEASURED_R,
    RELAXATION,
    Channels,
    Record,
)
from cosmiq.emulator._noise import NoiseModel, child_seed, uniforms

F64 = torch.float64
JUMPS_LAYOUT = (
    "N loss times (u·T, atom by atom), N loss measurements (atom by atom), the first jump's "
    "threshold E = -ln(u), then per jump its channel uniform and the next threshold"
)
"""The pinned layout of a trajectory's jumps stream (contracts §A2, §A4)."""


@dataclass(frozen=True)
class Rates:
    """T2's rates per atom, 1/µs: Γ₁ = 1/T1 for relaxation, 2Γ₂ for dephasing (L₂†L₂ = 2Γ₂·n)."""

    relaxation: float
    dephasing: float

    @property
    def total(self) -> float:
        """Γ₁ + 2Γ₂: each atom's damping rate, the rate of ‖ψ‖²'s decay per unit ⟨nᵢ⟩."""
        return self.relaxation + self.dephasing


def rates(model: NoiseModel) -> Rates | None:
    """The model's T2 rates, or None when T2 is off (no `hardware`, or no coherence value)."""
    if not model.hardware:
        return None
    t1 = model.values.get("coherence.t1_rydberg")
    relaxation = 0.0 if t1 is None else 1.0 / float(t1)
    dephasing = 2.0 * float(model.value("coherence.dephasing_rate"))
    if relaxation == 0 and dephasing == 0:
        return None
    return Rates(relaxation, dephasing)


def mid_loss(model: NoiseModel) -> float:
    """The probability of losing an atom during the sequence (0 without `hardware`)."""
    if not model.hardware:
        return 0.0
    return float(model.value("loss.sequence_probability"))


def ramp_filter(
    omega: torch.Tensor, dt: float, shortfall: float, tau: float, *, detach: bool = True
) -> torch.Tensor:
    """Ω [B, n_t] (rad/µs per cell) through the ramp filter: Ω̃ = (1 - A)·Ω + A·y, with y the
    first-order low-pass dy/dt = (Ω - y)/τ, y(0) = 0, of the piecewise-constant Ω; each cell's
    value is the exact cell average. A = 1 for cosmiq-ref-1 (`_noise.ramp_fit`). It keeps Ω's
    graph (Stage 6: `density_matrix` and `gradient="trajectory"` differentiate through it), and
    detaches it only with `detach` (split's forward-only `hardware` runs, as in 5a)."""
    if tau <= 0:
        return omega
    x = omega.detach() if detach else omega
    decay = math.exp(-dt / tau)
    weight = shortfall * tau / dt * (1.0 - decay)  # the cell average of A·(y - Ω)·e^{-t/τ}
    y = torch.zeros_like(x[:, 0])
    out = []
    for cell in range(x.shape[1]):
        level = x[:, cell]
        out.append(level + weight * (y - level))
        y = level + (y - level) * decay
    return torch.stack(out, 1)


def lost_atoms(
    seeds: Sequence[int], counts: Sequence[int], present: torch.Tensor, probability: float
) -> torch.Tensor:
    """[R, N] bool: the atoms the T0 loss draw loses, per trajectory, read from the shots
    stream (`seeds`) exactly where `_sampling.sample` reads its first shot's loss uniforms,
    for a trajectory of `counts[r]` shots (1 in expectation mode). Empty sites aren't lost."""
    rows, atoms = present.shape
    lost = torch.zeros(rows, atoms, dtype=torch.bool)
    for r, (seed, count) in enumerate(zip(seeds, counts, strict=True)):
        u = uniforms(seed, count * (1 + 2 * atoms))[count : count + atoms]
        lost[r] = u < probability
    return lost & (present.detach().cpu() > 0.5)


class Trajectories:
    """One chunk's quantum jumps and losses: `boundary` is the engine's per-cell callback
    (`Problem.boundary`), `masked` writes the losses' drive masks into Ω. The rows are
    trajectories `rows` of a run with `trajectories` per batch row, seeded from `root`. With
    `recording` (`gradient="trajectory"`), `record` gets every jump and measurement, and notes a
    deferred jump (`Record`)."""

    def __init__(
        self,
        rows: range,
        trajectories: int,
        root: int,
        *,
        atoms: int,
        cells: int,
        rates: Rates | None,
        lost: torch.Tensor | None,
        device: torch.device,
        recording: bool = False,
    ) -> None:
        self.atoms, self.cells, self.rates = atoms, cells, rates
        self.generators = []
        heads = []
        for r in rows:
            b, k = divmod(r, trajectories)
            generator = torch.Generator(device="cpu")
            generator.manual_seed(child_seed(root, b, k, "jumps"))
            heads.append(torch.rand(2 * atoms + 1, generator=generator, dtype=F64))
            self.generators.append(generator)
        head = torch.stack(heads)
        self.loss_cell = torch.floor(head[:, :atoms] * cells).clamp(max=cells - 1).long()
        self.measure = head[:, atoms : 2 * atoms]
        self.threshold = -torch.log(head[:, 2 * atoms])
        self.clock = torch.zeros(len(self.generators), dtype=F64)
        self.lost = (
            torch.zeros(len(self.generators), atoms, dtype=torch.bool) if lost is None else lost
        )
        self.relaxations = self.dephasings = 0
        self.record = None
        if recording:
            relax, dephase = (0.0, 0.0) if rates is None else (rates.relaxation, rates.dephasing)
            self.record = Record(relax, dephase, [[] for _ in self.generators])

    def damping(self, device: torch.device) -> torch.Tensor:
        """[N]: each atom's damping rate Γ₁ + 2Γ₂ (`Problem.damping`)."""
        total = 0.0 if self.rates is None else self.rates.total
        return torch.full((self.atoms,), total, dtype=F64, device=device)

    def channels(self, device: torch.device) -> Channels:
        """`method="density_matrix"`'s form of the same noise (`Problem.channels`, contracts
        §A1): T2's rates as exact channels, Γ₁ and the pure dephasing Γ_φ = Γ₂ (half the
        L₂†L₂ rate), and each lost atom's loss cell, from the same head of the jumps stream (no
        jump is drawn)."""
        relaxation = 0.0 if self.rates is None else self.rates.relaxation
        dephasing = 0.0 if self.rates is None else self.rates.dephasing / 2
        loss = None
        if bool(self.lost.any()):
            loss = torch.where(self.lost, self.loss_cell, -1).to(device)
        return Channels(
            torch.full((self.atoms,), relaxation, dtype=F64, device=device),
            torch.full((self.atoms,), dephasing, dtype=F64, device=device),
            loss,
        )

    def masked(self, omega: torch.Tensor) -> torch.Tensor:
        """Ω [R, n_t, N] with each lost atom's drive 0 from the cell after its loss cell."""
        if not bool(self.lost.any()):
            return omega
        cells = torch.arange(self.cells)[None, :, None]
        mask = (cells > self.loss_cell[:, None, :]) & self.lost[:, None, :]
        return omega.masked_fill(mask.to(omega.device), 0.0)

    def boundary(self, k: int, state: torch.Tensor, decay: torch.Tensor | None) -> None:
        """At the boundary before cell k (k = n_t: the end): the clock gains cell k - 1's norm
        decay (`decay`, from the engine), then the jumps due at its end, then its losses."""
        if decay is not None and self.rates is not None:
            self.clock += decay.cpu()
            due = (self.clock >= self.threshold).nonzero().flatten()
            if len(due):
                self._jumps(k, due, state, self.rates)
        if k > 0:
            due = ((self.loss_cell == k - 1) & self.lost).nonzero()
            for i in sorted(set(due[:, 1].tolist())):  # atom by atom, in order
                self._measure(k, due[due[:, 1] == i, 0], i, state)

    def _jumps(self, k: int, due: torch.Tensor, state: torch.Tensor, rates: Rates) -> None:
        """One jump in each row of `due` (CPU int64): (channel, atom) ∝ (Γ₁·⟨nᵢ⟩, 2Γ₂·⟨nᵢ⟩)
        from the row's channel uniform, then a new threshold. A row with nothing in r keeps
        its clock and draws nothing: it jumps at a later boundary."""
        rows = state.index_select(0, due.to(state.device))
        n = _marginals(rows, self.atoms)
        cumulative = torch.cumsum(torch.cat([rates.relaxation * n, rates.dephasing * n], 1), 1)
        total = cumulative[:, -1]
        able = (total > 0).nonzero().flatten()
        if self.record is not None and len(able) < len(due):
            self.record.deferred = True
        if not len(able):
            return
        rows, cumulative, total = rows[able.to(rows.device)], cumulative[able], total[able]
        jumped = due[able]
        drawn = torch.stack(
            [torch.rand(2, generator=self.generators[r], dtype=F64) for r in jumped.tolist()]
        )  # per row: the channel uniform, then the next E
        target = (drawn[:, 0] * total)[:, None]
        choice = torch.searchsorted(cumulative, target, right=True)[:, 0].clamp(
            max=2 * self.atoms - 1
        )
        relax = choice < self.atoms
        atom = choice % self.atoms
        for i in sorted(set(atom.tolist())):
            view = rows.view(len(rows), 1 << i, 2, -1)
            down = ((atom == i) & relax).to(rows.device)
            if bool(down.any()):  # relaxation, |g⟩⟨r|ᵢ: the r half moves to g
                view[down, :, 0, :] = view[down, :, 1, :]
                view[down, :, 1, :] = 0
            kept = ((atom == i) & ~relax).to(rows.device)
            if bool(kept.any()):  # dephasing, nᵢ: the g half goes
                view[kept, :, 0, :] = 0
        _normalise(rows)
        state.index_copy_(0, jumped.to(state.device), rows)
        self.relaxations += int(relax.sum())
        self.dephasings += int((~relax).sum())
        self.clock[jumped] = 0.0
        self.threshold[jumped] = -torch.log(drawn[:, 1])
        if self.record is not None:
            for r, a, down in zip(jumped.tolist(), atom.tolist(), relax.tolist(), strict=True):
                self.record.events[r].append((k, a, RELAXATION if down else DEPHASING))

    def _measure(self, k: int, due: torch.Tensor, i: int, state: torch.Tensor) -> None:
        """Atom i of each row of `due` measured (Born, from its measurement uniform), put in g
        and the row renormalised."""
        index = due.to(state.device)
        rows = state.index_select(0, index)
        up = (self.measure[due, i] < _marginals(rows, self.atoms)[:, i]).to(rows.device)
        view = rows.view(len(rows), 1 << i, 2, -1)
        view[up, :, 0, :] = view[up, :, 1, :]  # read r: |g⟩⟨r|ᵢ; else projected on g
        view[:, :, 1, :] = 0
        _normalise(rows)
        state.index_copy_(0, index, rows)
        if self.record is not None:
            for r, read in zip(due.tolist(), up.tolist(), strict=True):
                self.record.events[r].append((k, i, MEASURED_R if read else MEASURED_G))


def _marginals(rows: torch.Tensor, atoms: int) -> torch.Tensor:
    """[M, N] float64 on the CPU: ⟨nᵢ⟩ of each row of [M, D], normalised."""
    p = rows.real.to(F64) ** 2 + rows.imag.to(F64) ** 2
    count = len(rows)
    total = p.sum(1)
    n = torch.stack([p.view(count, 1 << i, 2, -1)[:, :, 1, :].sum((1, 2)) for i in range(atoms)], 1)
    marginals: torch.Tensor = (n / total[:, None]).cpu()
    return marginals


def _normalise(rows: torch.Tensor) -> None:
    """Each row of [M, D] to norm 1, in place."""
    norms = torch.linalg.vector_norm(rows.to(torch.complex128), dim=1)
    rows /= norms.to(rows.dtype)[:, None]
