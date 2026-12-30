"""The contract between the emulator's front end and its engine (Stage 2, WP0).

The front end (`_api`, `_noise`, `_observables`, `_sampling`) turns a schedule and a noise
model into a `Problem`: per-cell, per-atom drive tensors for every batch row, plus the atom
positions. The engine (`_engine` and the modules behind it) evolves a `Problem` and knows
nothing about devices, noise, observables or shots.

Units are cosmiq's: µs, µm, rad/µs, rad, rad·µm⁶/µs. The basis is `CONVENTIONS.state_order`:
index b = Σᵢ sᵢ·2^(N-1-i), with sᵢ = 0 for g and 1 for r, so atom 0 is the most significant bit.

Within cell k (length `dt`, cells back to back from t = 0), atom i feels the constant
single-atom Hamiltonian, in the (g, r) basis:

    hᵢ = [[ 0,                     omega[b,k,i]·e^{-i·phase[b,k]}/2 ],
          [ omega[b,k,i]·e^{+i·phase[b,k]}/2,    -detuning[b,k,i]   ]]

plus the interaction diagonal V = Σ_{i<j} c6/|rᵢ - rⱼ|⁶·sᵢsⱼ. An atom with `omega` = 0 in
every cell stays in g and never interacts: that's how the front end masks out empty sites and
badly prepared atoms. The `dense` method evolves exactly this cell model, and every other
method converges to it.

**The extension for `noise="hardware"`** (Stage 5a, contracts §A2): three things the front end
turns the noise model into, so the engine still knows no calibration, channel or seed.

- **Per-cell diagonal damping rates** (`Problem.damping`, [N], 1/µs): every cell evolves under
  the non-Hermitian H_eff = H - (i/2)·Σᵢ damping[i]·nᵢ, the same rates in every cell (like V).
  `split` folds the damping into its diagonal phase step as a magnitude,
  exp(-½·Σᵢ damping[i]·sᵢ·c·τ) for a phase stage of weight c, and renormalises every row to its
  initial norm at the end of every cell.
- **A per-cell callback** (`Problem.boundary`): called at every cell boundary k = 0..n_t (k = 0
  before the first cell, k = n_t after the last) as `boundary(k, state, decay, rerun)`, with the
  state [B, D], in `CONVENTIONS.state_order`, normalised when there's damping. `decay` is each
  row's norm decay over the cell just ended, -ln(‖ψ̃_end‖²/‖ψ̃_start‖²) in float64, taken before
  the renormalisation (the integral of the damping's expectation over the cell: a jump clock's
  exact step); None at k = 0 and without damping. The callback may change rows in place
  (quantum jumps, projective measurements), leaving each row with its initial norm: the next
  cell starts from what it leaves. `rerun(rows, x)` (None at k = 0) runs the cell just ended
  again for rows `rows` (CPU int64) of the batch from x [M, D] (rows of their initial norms)
  and returns (the state after it, rescaled to those norms, and its decay or None), as the
  engine runs a cell: a jump placed at the start of that cell (`_hardware`) starts it again.
- **Per-row drive masks starting at a cell** are `omega` = 0 from that cell on, for that row and
  atom: the front end writes them into `omega`. With the callback having projected the atom on
  g at the boundary before, it then stays in g, doesn't interact, and isn't damped (nᵢ = 0).

A problem with damping or a callback runs on `split` only (`method="auto"` resolves to it;
`krylov` and `dense` refuse the non-Hermitian evolution), not on Triton, and never with inputs
that require grad (forward only until Stage 6). `split`'s error control runs on the problem
without damping or callback and fixes n_sub; the run itself is a separate one at that n_sub,
and `EngineInfo.error_estimate` is the noiseless discretisation's.

**The extension for `method="density_matrix"`** (Stage 6a, contracts §A1): `Problem.channels`,
the same noise as exact channels on rho instead of jumps on ψ.

- **Each atom's single-atom channel,** relaxation L₁ = √Γ₁·|g⟩⟨r|ᵢ and pure dephasing at Γ_φ
  (L₂ = √(2Γ_φ)·nᵢ): over a time t, rho_rr → e^{-Γ₁t}·rho_rr,
  rho_gg → rho_gg + (1 - e^{-Γ₁t})·rho_rr and
  the coherences rho_gr, rho_rg → e^{-(Γ₁/2 + Γ_φ)t}·rho_gr, acting through every cell.
- **Loss during the sequence,** per row and atom: at the end of cell `loss_cell[b, i]`, after the
  cell's last step, atom i gets the channel K₀ = |g⟩⟨g|, K₁ = |g⟩⟨r| (its populations merge into
  g, its coherences go to 0), atoms in increasing order. The front end masks its drive from the
  next cell on, as for 5a's losses.

Only `density_matrix` takes `channels`; it refuses damping and a callback, which are
the state vector's forms of the same noise.

**The extension for `gradient="trajectory"`** (Stage 6a, contracts §A2, experimental): an open
problem whose inputs require grad, on `split` (torch-kron or torch-ref), N ≤ 6, with a
`Problem.record` that the callback fills. The engine runs the unchanged forward (no grad) as
the record pass, then replays the same rows with autograd (`_trajectory`), applying the
recorded events at their recorded boundaries; `Evolution.score` is each row's differentiable
log p(record).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import torch

from cosmiq._errors import FormatError

Method = Literal["auto", "split", "krylov", "dense", "density_matrix"]
Backend = Literal["auto", "torch-ref", "torch-kron", "triton", "rust"]
Precision = Literal["auto", "single", "double"]
Gradient = Literal["auto", "adjoint", "checkpoint", "none", "trajectory"]
Cells = Literal["midpoint", "cf4"]
Threads = int | Literal["auto", "torch"]

RELAXATION, DEPHASING, MEASURED_R, MEASURED_G = 0, 1, 2, 3
"""A `Record` event's kinds: a relaxation or dephasing jump at the end of its cell, a loss
measurement's outcome."""
EARLY_RELAXATION, EARLY_DEPHASING = 4, 5
"""A `Record` event's kinds: a relaxation or dephasing jump placed at the start of its cell
(`_hardware`'s nearest-boundary rule); `EARLY` maps either to its jump."""
EARLY = {EARLY_RELAXATION: RELAXATION, EARLY_DEPHASING: DEPHASING}
JUMPS = (RELAXATION, DEPHASING, EARLY_RELAXATION, EARLY_DEPHASING)


Rerun = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]
"""`Problem.boundary`'s `rerun(rows, x)`: the cell just ended again for those rows (the module
docstring)."""
Boundary = Callable[[int, torch.Tensor, torch.Tensor | None, Rerun | None], None]
"""`Problem.boundary`: `boundary(k, state, decay, rerun)` (the module docstring)."""


@dataclass(frozen=True, eq=False)
class Channels:
    """`method="density_matrix"`'s channels (the module docstring), validated with the
    `Problem` that holds them."""

    relaxation: torch.Tensor
    """[N] float64, 1/µs, ≥ 0: Γ₁ = 1/T1 per atom."""
    dephasing: torch.Tensor
    """[N] float64, 1/µs, ≥ 0: Γ_φ per atom, the g-r coherence's pure dephasing rate."""
    loss_cell: torch.Tensor | None = None
    """[B, N] int64: the cell at whose end atom i of row b is lost, or -1 where it isn't; None
    when nothing is lost."""


@dataclass(eq=False)
class Record:
    """`gradient="trajectory"`'s jump record: the callback (`Problem.boundary`) appends each
    row's events in order during the forward, and the replay applies them. `relaxation` (Γ₁,
    L₁ = √Γ₁·|g⟩⟨r|ᵢ) and `dephasing` (the L₂†L₂ rate, L₂ ∝ nᵢ) are the jumps' rates, 1/µs."""

    relaxation: float
    dephasing: float
    events: list[list[tuple[int, int, int]]]
    """Per row, (boundary k, atom, kind) in the order they happened: at boundary k (after cell
    k - 1) cell k - 1's jump at its end, then its measurements in increasing atom order, then
    cell k's jumps placed at its start, in order (kind: `RELAXATION`, `DEPHASING`, `MEASURED_R`,
    `MEASURED_G`, `EARLY_RELAXATION`, `EARLY_DEPHASING`)."""
    deferred: bool = False
    """True when a row was due a jump with nothing in r (it kept its clock): such a record's
    probability isn't the replay's, so the gradient is refused."""


@dataclass(frozen=True, eq=False)
class Problem:
    """What the engine evolves. Validated on construction (FormatError on a broken shape).

    `omega`, `phase` and `detuning` are float64 and may require grad: the engine returns
    gradients with respect to them. `positions` never requires grad. All tensors live on one
    torch device; the engine moves nothing.
    """

    dt: float
    """µs: the length of every cell."""
    omega: torch.Tensor
    """[B, n_t, N] float64, rad/µs, ≥ 0: Ωᵢ per cell."""
    phase: torch.Tensor
    """[B, n_t] float64, rad: the global laser phase φ per cell."""
    detuning: torch.Tensor
    """[B, n_t, N] float64, rad/µs: Δᵢ per cell (global, local and noise terms already summed)."""
    positions: torch.Tensor
    """[P, N, 2] float64, µm, with P = 1 (shared by every row) or P = B (one per row)."""
    c6: float
    """rad·µm⁶/µs."""
    initial: torch.Tensor | None = None
    """[B, D] complex, normalised per row, or None for |g…g⟩. May require grad (Stage 3)."""
    damping: torch.Tensor | None = None
    """[N] float64, 1/µs, ≥ 0: each atom's damping rate (the module docstring), or None."""
    boundary: Boundary | None = field(default=None, compare=False)
    """The per-cell callback (the module docstring), or None."""
    channels: Channels | None = None
    """`density_matrix`'s channels and losses (the module docstring), or None."""
    record: Record | None = field(default=None, compare=False)
    """`gradient="trajectory"`'s record, filled by `boundary` (the module docstring), or None."""

    def __post_init__(self) -> None:
        if not (isinstance(self.dt, float) and math.isfinite(self.dt) and self.dt > 0):
            raise FormatError(f"dt must be a positive, finite float of µs, got {self.dt!r}")
        if not (isinstance(self.c6, float) and math.isfinite(self.c6) and self.c6 > 0):
            raise FormatError(f"c6 must be a positive, finite float, got {self.c6!r}")
        omega, phase, detuning, positions = self.omega, self.phase, self.detuning, self.positions
        for name, tensor, dims in (
            ("omega", omega, 3),
            ("phase", phase, 2),
            ("detuning", detuning, 3),
            ("positions", positions, 3),
        ):
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float64:
                raise FormatError(f"{name} must be a float64 tensor")
            if tensor.dim() != dims:
                raise FormatError(f"{name} must have {dims} dimensions, got {tuple(tensor.shape)}")
        batch, cells, atoms = omega.shape
        if batch < 1 or cells < 1 or atoms < 1:
            raise FormatError(
                f"omega must be [B, n_t, N] with every size >= 1, got {(batch, cells, atoms)}"
            )
        if tuple(detuning.shape) != (batch, cells, atoms):
            raise FormatError(
                f"detuning must be {(batch, cells, atoms)}, got {tuple(detuning.shape)}"
            )
        if tuple(phase.shape) != (batch, cells):
            raise FormatError(f"phase must be {(batch, cells)}, got {tuple(phase.shape)}")
        if positions.shape[0] not in (1, batch) or tuple(positions.shape[1:]) != (atoms, 2):
            raise FormatError(
                f"positions must be [1 or {batch}, {atoms}, 2], got {tuple(positions.shape)}"
            )
        if positions.requires_grad:
            raise FormatError("positions are fixed numbers; they can't require grad")
        devices = {t.device for t in (omega, phase, detuning, positions)}
        if self.initial is not None:
            initial = self.initial
            if not isinstance(initial, torch.Tensor) or not initial.is_complex():
                raise FormatError("initial must be a complex tensor")
            if tuple(initial.shape) != (batch, 2**atoms):
                raise FormatError(
                    f"initial must be {(batch, 2**atoms)}, got {tuple(initial.shape)}"
                )
            devices.add(initial.device)
        if self.damping is not None:
            damping = self.damping
            if not isinstance(damping, torch.Tensor) or damping.dtype != torch.float64:
                raise FormatError("damping must be a float64 tensor")
            if tuple(damping.shape) != (atoms,):
                raise FormatError(f"damping must be [{atoms}], got {tuple(damping.shape)}")
            if damping.requires_grad:
                raise FormatError("damping is fixed numbers; it can't require grad")
            if not bool(torch.isfinite(damping).all()) or bool((damping < 0).any()):
                raise FormatError("damping must be finite and >= 0")
            devices.add(damping.device)
        if self.boundary is not None and not callable(self.boundary):
            raise FormatError("boundary must be a callable (cell, state, decay, rerun) -> None")
        if self.channels is not None:
            devices |= _check_channels(self.channels, batch, cells, atoms)
        if self.record is not None:
            if not isinstance(self.record, Record):
                raise FormatError(f"record must be a Record, not {type(self.record).__name__}")
            if self.boundary is None or len(self.record.events) != batch:
                raise FormatError(
                    f"a record needs the callback that fills it and one list per row ({batch})"
                )
        if len(devices) != 1:
            raise FormatError(
                f"every tensor must be on one device, got {sorted(map(str, devices))}"
            )
        for name, tensor in (
            ("omega", omega),
            ("phase", phase),
            ("detuning", detuning),
            ("positions", positions),
        ):
            if not bool(torch.isfinite(tensor.detach()).all()):
                raise FormatError(f"{name} holds a non-finite value")
        if bool((omega.detach() < 0).any()):
            raise FormatError("omega must be >= 0")

    @property
    def batch_size(self) -> int:
        return int(self.omega.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.omega.shape[1])

    @property
    def n_atoms(self) -> int:
        return int(self.omega.shape[2])

    @property
    def open(self) -> bool:
        """True with damping or a callback: an open-system (`noise="hardware"`) problem."""
        return self.damping is not None or self.boundary is not None


def _check_channels(channels: object, batch: int, cells: int, atoms: int) -> set[torch.device]:
    """FormatError on broken `Problem.channels`; their tensors' devices."""
    if not isinstance(channels, Channels):
        raise FormatError(f"channels must be a Channels, not {type(channels).__name__}")
    devices = set()
    for name, rates in (("relaxation", channels.relaxation), ("dephasing", channels.dephasing)):
        if not isinstance(rates, torch.Tensor) or rates.dtype != torch.float64:
            raise FormatError(f"channels.{name} must be a float64 tensor")
        if tuple(rates.shape) != (atoms,):
            raise FormatError(f"channels.{name} must be [{atoms}], got {tuple(rates.shape)}")
        if rates.requires_grad:
            raise FormatError(f"channels.{name} is fixed numbers; it can't require grad")
        if not bool(torch.isfinite(rates).all()) or bool((rates < 0).any()):
            raise FormatError(f"channels.{name} must be finite and >= 0")
        devices.add(rates.device)
    lost = channels.loss_cell
    if lost is not None:
        if not isinstance(lost, torch.Tensor) or lost.dtype != torch.int64:
            raise FormatError("channels.loss_cell must be an int64 tensor")
        if tuple(lost.shape) != (batch, atoms):
            raise FormatError(
                f"channels.loss_cell must be {(batch, atoms)}, got {tuple(lost.shape)}"
            )
        if bool(((lost < -1) | (lost >= cells)).any()):
            raise FormatError(f"channels.loss_cell must be -1 or a cell in [0, {cells})")
        devices.add(lost.device)
    return devices


@dataclass(frozen=True)
class EngineOptions:
    """How to evolve. The engine resolves every "auto" and reports what it chose."""

    method: Method = "auto"
    """"auto": `split` whenever a gradient may be needed (D36); otherwise `split` unless the
    error control needs more than the device class's `n_sub_max` substeps, then `krylov`.
    "density_matrix" evolves rho, with `Problem.channels` (`_density`): N ≤ 12, gradients
    N ≤ 10, complex128, Strang only, on rust, torch-kron or torch-ref."""
    backend: Backend = "auto"
    """"auto": on the CPU in complex128, `rust`, the compiled engine (`cosmiq._rs`), for split,
    dense, density_matrix, krylov and uᵢ; elsewhere `torch-kron`, or `triton` when it has proved
    itself (plan §4.5). "rust" asks for the engine (the CPU and complex128 only);
    "torch-kron" and "torch-ref" run torch's path everywhere, as 0.2.0 did."""
    precision: Precision = "auto"
    """"auto": double on the CPU; single storage with float64 phases and reductions on CUDA."""
    gradient: Gradient = "auto"
    """"auto": the reversible adjoint, falling back to checkpointing (at most 64 saved states)
    when the certificate fails; under `density_matrix`, autograd checkpointed per cell. "none"
    refuses inputs that require grad. "trajectory" (experimental, an open problem with a
    `Problem.record`): the record pass and its replay (the module docstring)."""
    tol: float | None = None
    """The error target, for `split` the Richardson estimate ‖ψ_n/2 - ψ_n‖₂/(2^p - 1) of the
    kept run (with a margin) plus its rounding term. None: 1e-6 in double, 1e-4 in single."""
    max_memory: int | None = None
    """Bytes the engine may use. None: 80% of free GPU memory, or half the machine's RAM."""
    n_sub: int | None = None
    """`split`'s substeps per cell, taken as given with `order`: the error control doesn't
    run, so `tol` is refused with it, and the report has no estimate. For a run that must take
    the very steps of an earlier one, with its precision and backend: the front end's
    checkpointed chunks recompute their forward this way, with the first forward's choices
    (`_engine.repeat`)."""
    order: Literal[2, 4] | None = None
    """The split order that goes with `n_sub`: 2 for Strang, 4 for the fourth-order scheme."""
    cells: Cells = "midpoint"
    """How the front end turned each cell of the user's dt into the problem's cells.
    "midpoint": one cell, the drive at its midpoint (0.1.0). "cf4": two sub-cells of dt/2 whose
    drives are the fourth-order commutator-free blend at the cell's Gauss points (`_cells`), so
    the problem holds 2·n_t cells of dt/2. The engine reads it for its refusals (CF4_SCOPE:
    density_matrix, gradient="trajectory", an open problem) and `memory_estimate`'s `sub_cells`."""
    threads: Threads = "auto"
    """CPU intra-op threads for this call (`_threads`). "auto": cosmiq lowers torch's count from
    2^N·B by its table, and to the usable CPUs (affinity, cgroup quota), only while no count
    was set by the user; "torch": torch's own (0.1.0); an int k >= 1: exactly k. CUDA runs are
    untouched."""


@dataclass(frozen=True)
class Probe:
    """One run of `split`'s error control: ψ(T) at `n` substeps a cell."""

    n: int
    scheme: str
    """"Strang", or the fourth-order scheme's name."""
    backend: str
    dtype: str
    seconds: float


@dataclass(eq=False)
class EngineInfo:
    """What the engine did. `certificate` and `gradient_mode` are filled in by the backward
    pass, so read them after `loss.backward()`."""

    method: str
    backend: str | None
    dtype: str
    """"complex128" or "complex64"."""
    n_sub: int | None
    """Substeps per cell (`split`), None otherwise."""
    error_estimate: float | None
    re_estimated: bool
    """True when this run re-ran the error control."""
    estimate_seconds: float
    """Time spent on the error control's runs other than the one kept (`probes` lists them all,
    the kept one too): about half one forward pass when the first probe pair meets tol."""
    wall_seconds: float
    peak_memory: int | None
    """Bytes, when the device reports it."""
    notes: tuple[str, ...] = ()
    """Every fallback or automatic choice, in plain words ("triton off: self-test not run")."""
    certificate: float | None = None
    """‖ψ₀^rebuilt - ψ₀‖₂ from the adjoint's backward sweep."""
    gradient_mode: str | None = None
    """"adjoint" or "checkpoint" ("trajectory" for its replay; for `density_matrix`, "adjoint" on
    the rust backend and "autograd" on torch's, or for a second-order gradient), once a backward
    pass has run."""
    order: int | None = None
    """The split order (2 for Strang, 4 for the fourth-order scheme), None otherwise."""
    probes: tuple[Probe, ...] = ()
    """Every run of the error control, in order, with its time (`split`, and a split attempt
    before `krylov` or before complex128). The notes list them without the times, so that
    the notes stay a function of the problem and the options."""


@dataclass(eq=False)
class Evolution:
    """The engine's answer. `state` is ψ(T), [B, D], complex64 or complex128, differentiable
    with respect to the problem's `omega`, `phase`, `detuning` and `initial`; under
    `density_matrix`, rho(T) row-major, [B, D²] complex128 (`_density.populations` reads its
    diagonal)."""

    state: torch.Tensor
    info: EngineInfo = field(repr=False)
    score: torch.Tensor | None = field(default=None, repr=False)
    """`gradient="trajectory"`: each row's log p(record), [B] float64, differentiable (its value
    isn't used, only its gradient: the front end's score-function term); None otherwise."""
