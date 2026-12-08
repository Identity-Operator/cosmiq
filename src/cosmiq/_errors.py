"""cosmiq's exceptions, the structured `Violation` every device check reports, and the
emulator's refusal registry (Stage 6c-1, contracts C1-C3).

**The registry** (`REFUSALS`): every refusal the emulator raises on purpose has a stable code
and a kind (`Kind`). UNTESTED and FAILED refusals are *bypassable*: an
`Emulator(..., unverified="reason")` warns and runs past them (the blockade codes of contracts
C3.1 since 6c-1, and the full space's DM_SIZE, DM_GRAD_SIZE, TRAJ_SIZE, TRAJ_C64 and ENG_CPU
since 6c-2, the two size codes of gradients since their memory estimates were fixed in
6c-2's follow-up), but for the ones `held` hard (space="tensor"'s TN_SIZE, TN_GRAD, TN_BOND and
TN_DT: no escape hatch in v0.1, Stage 8.2). Every other kind stays hard. A refusal is raised
through one of three helpers:

- `Checks`, one per call, collects the pre-run checks of either space: `hit` records a
  bypassable code and returns (the site then continues per contracts C3.2), or raises at once
  for a hard one; `close` raises one error listing every hit, unless the emulator is
  unverified, when it returns them. An eager strict `Checks` (the full space's, 6c-2) raises a
  bypassable hit at once instead, as `refuse` would.
- `Accepted`, the engine's gate (6c-2): the codes one call bypassed, from `Checks.close`; its
  `hit` returns for those that are bypassable and raises any other, as `refuse` does. `STRICT`
  holds none.
- `refuse` raises a hard code anywhere else: at construction, in the engines, in a backward
  pass.

Each error is a private subclass of the type the site raised before (`CapabilityRefusal`,
`FormatRefusal`, `MemoryRefusal`, `RuntimeRefusal`), and carries `codes`, `refusals` and `hits`.
Its message has one line per hit, `[CODE] <message>`, with the measured value against the rule
for FAILED and the fix for a hard kind.
"""

import contextlib
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, NoReturn


class CosmiqError(Exception):
    """Base class of every error cosmiq raises on purpose."""


class FormatError(CosmiqError, ValueError):
    """A document or value that isn't valid cosmiq input (bad JSON, wrong shape, NaN)."""


class CapabilityError(CosmiqError):
    """The target can't represent what was asked (trap layouts, atom loss, ...)."""


@dataclass(frozen=True)
class Violation:
    r"""One broken device rule, with everything needed to understand and fix it.

    Values and limits are in cosmiq's units (µs, µm, rad/µs, rad, :math:`\mathrm{rad/\mu s^2}`),
    named by `unit`.
    """

    rule: str
    """The rule id: "R6", "R13", "RF", ..."""
    message: str
    """One line saying what's wrong."""
    device: str | None = None
    """The device and its capabilities version, "cosmiq-ref-1@1.0.0"."""
    field: str | None = None
    """The device-spec field that sets the limit, "analog.rydberg_global.amplitude.max"."""
    channel: str | None = None
    """"amplitude", "detuning", "phase", "local_detuning", or None for register rules."""
    t_start: float | None = None
    t_end: float | None = None
    """The time window, in µs."""
    atoms: tuple[int, ...] = ()
    """The atoms involved (register rules)."""
    index: int | None = None
    """The breakpoint (pwl) or segment (pwc) index within `channel`, for value rules."""
    batch_index: int | None = None
    value: float | None = None
    limit: float | None = None
    unit: str | None = None
    caused_by_rounding: bool = False
    """True when the value only broke the rule after discretisation."""
    envelope: Literal["target", "strict"] = "target"
    """Which limits rejected it: the target device's, or the strict envelope's."""
    parameters: tuple[str, ...] = ()
    """The nn.Parameter (or input) names the value depends on, when known."""
    fix: str | None = None
    """A hint for fixing it."""

    def __str__(self) -> str:
        parts = [f"[{self.rule}] {self.message}"]
        if self.fix:
            parts.append(f"fix: {self.fix}")
        return "\n  ".join(parts)


@dataclass
class ConstraintError(CosmiqError):
    """A program breaks one or more rules of its target device. Carries all of them."""

    violations: list[Violation] = field(default_factory=list)

    def __str__(self) -> str:
        count = len(self.violations)
        head = f"{count} device rule{'s' if count != 1 else ''} broken"
        return "\n".join([head, *(str(v) for v in self.violations)])


# --- the refusal registry (Stage 6c-1) -------------------------------------------------------

Kind = Literal["UNTESTED", "FAILED", "NOT_IMPLEMENTED", "INVALID", "LIMIT", "MISUSE"]
"""contracts C2:

- UNTESTED: the same code computes the whole request; there's no accuracy evidence;
- FAILED: tested under rules written first, and it missed its rule;
- NOT_IMPLEMENTED: the code would drop, ignore or mangle part of the request;
- INVALID: known to break, by measurement or by arithmetic;
- LIMIT: memory or a hardware budget;
- MISUSE: a wrong argument (only `PL_UNVERIFIED` and `GE_UNVERIFIED` are registered)."""

HARD_KINDS: frozenset[str] = frozenset({"NOT_IMPLEMENTED", "INVALID", "LIMIT", "MISUSE"})
"""The kinds `unverified=` never bypasses; their line names the fix (`Refusal.alternative`)."""
CODE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{2,40}$")
NOT_BYPASSABLE = "not bypassable by unverified="
"""The last line of an error raised through an unverified emulator: the codes it can't open."""
TENSOR_HELD = "space='tensor' has no unverified= bypass in v0.1"
"""Why space="tensor"'s untested codes (TN_SIZE, TN_GRAD, TN_BOND, TN_DT) are held hard
(Stage 8.2, contracts B2)."""


@dataclass(frozen=True)
class Refusal:
    """One registered refusal (contracts C1)."""

    code: str
    """^[A-Z][A-Z0-9_]{2,40}$, unique."""
    kind: Kind
    message: str
    """Stable text with str.format fields, filled per hit. A code whose sites word it
    differently takes the site's text as a field."""
    raises: type[Exception]
    """The type its sites raised before 6c (the error is a private subclass of it)."""
    alternative: str | None = None
    """The fix, for a hard kind where contracts C3 names one (added as "; fix: ...")."""
    measured: float | None = None
    """FAILED only: the measured value, unrounded."""
    rule: float | None = None
    """FAILED only: the rule it missed."""
    record: str | None = None
    """The note or record behind it."""
    held: str | None = None
    """Why an UNTESTED or FAILED code is held hard anyway (8.2: `TENSOR_HELD`; 6c-2 held
    DM_GRAD_SIZE and TRAJ_SIZE until 6c-2's follow-up fixed their memory estimates); through an
    unverified emulator its line ends with it."""

    @property
    def bypassable(self) -> bool:
        """True when `unverified=` warns and runs past it: UNTESTED or FAILED, and not held."""
        return self.kind in ("UNTESTED", "FAILED") and self.held is None


_NEAREST = (
    "space='full' (other registers would need a blockade-graph rule, which isn't designed yet)"
)
_ELSEWHERE = "space='full'"

_TABLE: tuple[Refusal, ...] = (
    # --- space="blockade" (contracts C3, the blockade table) -------------------------------
    Refusal(
        "BLK_REGISTER",
        "NOT_IMPLEMENTED",
        "this register of {n} atoms (nearest neighbours {nearest:.3f} µm) isn't a tested "
        "shape: {tested}, every atom within {tolerance} µm, row by row; rotated or reflected "
        "registers don't match",
        CapabilityError,
        alternative=_NEAREST,
    ),
    Refusal(
        "BLK_BAND",
        "NOT_IMPLEMENTED",
        "this register of {n} atoms (nearest neighbours {nearest:.3f} µm; the {low}-{high} µm "
        "band is refused, as testing found its largest errors there) isn't a tested shape: "
        "{tested}, every atom within {tolerance} µm, row by row; rotated or reflected registers "
        "don't match",
        CapabilityError,
        record="testing found its largest errors in this band, cause unknown",
    ),
    Refusal(
        "BLK_SIZE",
        "UNTESTED",
        "{subject}: {why}",
        CapabilityError,
        record="the tested sizes are listed in Claims and limits",
    ),
    Refusal("BLK_CELL", "UNTESTED", "{label}: {why}", CapabilityError),
    Refusal(
        "BLK_UNRUN",
        "UNTESTED",
        "{label} is refused: {reason}",
        CapabilityError,
        record="not run, so no evidence either way",
    ),
    Refusal(
        "BLK_FAILED",
        "FAILED",
        "{label} is refused: {reason}",
        CapabilityError,
        measured=1.0022708198137997e-3,
        rule=1e-3,
        record="compared with the full space on the device's 4 ns clock",
    ),
    Refusal(
        "BLK_C64",
        "UNTESTED",
        "{label}: complex64 (precision='single') runs {where}",
        CapabilityError,
    ),
    Refusal("BLK_CUDA", "UNTESTED", "{label}{why}; fix: device='cpu'", CapabilityError),
    Refusal(
        "BLK_LEVEL",
        "UNTESTED",
        "{what}: this cell was tested in densities only (the sweeps at 28-35 atoms, and "
        "complex64, which was compared with complex128 in densities); fix: ask for density()",
        CapabilityError,
    ),
    Refusal(
        "BLK_GRAD_OBS",
        "UNTESTED",
        "{name}: gradients in space='blockade' are tested for final densities only (class f); "
        "fix: ask for density(), or detach the program",
        CapabilityError,
    ),
    Refusal(
        "BLK_GRAD_CLASS",
        "UNTESTED",
        "gradients in space='blockade' are tested only on one gradient layout (class f), "
        "not on {cls}; fix: detach the program's parameters, or use the class f layout",
        CapabilityError,
    ),
    Refusal("BLK_GRAD_KNOTS", "UNTESTED", "{where}{why}", CapabilityError),
    Refusal(
        "BLK_DT",
        "UNTESTED",
        "space='blockade' runs on 20 ns cells, as tested; dt must be None or 0.02, not {dt!r}",
        CapabilityError,
    ),
    Refusal(
        "BLK_C6",
        "UNTESTED",
        "space='blockade' was tested with C6 = {tested} rad·µm⁶/µs; this device's is {c6}",
        CapabilityError,
    ),
    Refusal(
        "BLK_READOUT_CUDA",
        "UNTESTED",
        "readout errors in space='blockade' were tested on the CPU, not on CUDA; fix: "
        "device='cpu', or noise=None",
        CapabilityError,
    ),
    Refusal(
        "BLK_PROGRAM",
        "NOT_IMPLEMENTED",
        "{where}{why}",
        CapabilityError,
        alternative="space='full' (other programs would need rules nobody has designed or tested)",
    ),
    Refusal("BLK_STEP", "NOT_IMPLEMENTED", "{where}{why}", CapabilityError, alternative=_ELSEWHERE),
    Refusal(
        "BLK_FEATURES",
        "NOT_IMPLEMENTED",
        "{where}a local detuning makes a feature program: {why}",
        CapabilityError,
        alternative="space='full' (no cosmiq program matches a tested feature program)",
    ),
    Refusal(
        "BLK_GRAD_PHASE",
        "NOT_IMPLEMENTED",
        "gradients in space='blockade' are taken only with respect to the Ω and Δ knots of "
        "class f, not the {name} (its gradient would come out 0)",
        CapabilityError,
        alternative=_ELSEWHERE,
    ),
    Refusal(
        "BLK_GRAD_READOUT",
        "NOT_IMPLEMENTED",
        "gradients in space='blockade' are taken with respect to class f's knots only, not the "
        "readout errors",
        CapabilityError,
        alternative="detach the readout errors",
        record="kept refused until a test covers it",
    ),
    Refusal(
        "BLK_C64_OMEGA_GRAD",
        "NOT_IMPLEMENTED",
        "a complex64 step takes Ω as a constant: no gradient with respect to Ω in complex64",
        CapabilityError,
        alternative="complex128 (precision='double')",
    ),
    Refusal(
        "BLK_OBSERVABLE",
        "NOT_IMPLEMENTED",
        "{name}: space='blockade' measures density(), correlation(), probabilities() and "
        "projector(...) only (diagonal() weights weren't tested)",
        CapabilityError,
        alternative="weight probabilities() yourself",
        record="kept refused until a test covers it",
    ),
    Refusal(
        "BLK_SAMPLES_ONLY",
        "NOT_IMPLEMENTED",
        "samples-only mode wasn't tested with space='blockade', and its path doesn't implement "
        "it (it would return the expectations samples-only mode hides)",
        CapabilityError,
    ),
    Refusal(
        "BLK_OPTIONS",
        "NOT_IMPLEMENTED",
        "space='blockade' {why}",
        CapabilityError,
        alternative="leave method and backend 'auto', gradient 'auto', 'checkpoint' or 'none', "
        "and tol None",
    ),
    Refusal(
        "BLK_STATE",
        "NOT_IMPLEMENTED",
        "keep_state and initial= are refused in space='blockade': its state is the dressed "
        "subspace amplitudes, not a 2^N vector",
        CapabilityError,
        alternative="ask for observables or shots, or use space='full'",
    ),
    Refusal(
        "BLK_NOISE",
        "NOT_IMPLEMENTED",
        "{why}",
        CapabilityError,
        alternative="NoiseModel.from_spec(spec, include=['spam']) without "
        "spam.preparation_error, or noise=None",
    ),
    Refusal(
        "BLK_MPS",
        "NOT_IMPLEMENTED",
        "the emulator doesn't run on 'mps': it has no complex128",
        FormatError,
        alternative="device='cpu' or 'cuda'",
    ),
    Refusal(
        "BLK_ATOMS_63",
        "NOT_IMPLEMENTED",
        "{shape} has {n} atoms: the blockade subspace's keys are int64 bit masks, so it holds "
        "at most 63",
        CapabilityError,
    ),
    Refusal(
        "BLK_REGIME",
        "INVALID",
        "{where}the regime check fails: min G/(Ω·w) = {gap:.4g} < κ = {kappa:g} (G = V - "
        "max(Δ + local detuning) on a blockade edge); below κ, measured errors reached 0.44; "
        "passing the check is necessary, not sufficient",
        CapabilityError,
        alternative="a lower Ω or Δ, or space='full'",
        record="below κ, testing measured errors up to 0.44",
    ),
    Refusal(
        "BLK_JUMP",
        "INVALID",
        "{where}the phase step of {step:+.4g} rad fails the jump rule: leakage {leak:.3g} > "
        "{limit:g} on a blockade edge (the subspace drops the leaked norm, 2.5e-3 to 7.3e-3 in "
        "testing; the rule caps its estimate: a design rule, not a measured break)",
        CapabilityError,
        alternative="a smaller step, or space='full'",
    ),
    Refusal(
        "BLK_DT_GRID",
        "INVALID",
        "dt = {dt!r} µs doesn't divide the 2 µs step time (2.0/dt = {ratio!r}), so a phase "
        "step can't sit on a cell boundary",
        CapabilityError,
        alternative="a dt that divides 2 µs",
    ),
    Refusal(
        "BLK_FRAME",
        "INVALID",
        "the frame series didn't converge",
        RuntimeError,
        alternative=_ELSEWHERE,
    ),
    Refusal(
        "BLK_MEMORY",
        "LIMIT",
        "{shape}: the blockade run needs about {estimate} bytes (D_P = {dp}), above the "
        "{budget}-byte memory budget",
        MemoryError,
        alternative="max_memory=, a smaller register or a bigger machine",
    ),
    # --- the full space (contracts C3, the full-space table; the first five bypassable since
    # 6c-2: DM_GRAD_SIZE and TRAJ_SIZE once 6c-2's follow-up fixed their memory estimates)
    Refusal(
        "DM_SIZE",
        "UNTESTED",
        "method='density_matrix' takes at most {limit} atoms (rho is {mib:.0f} MiB a row "
        "there); this problem has {atoms}",
        FormatError,
    ),
    Refusal(
        "DM_GRAD_SIZE",
        "UNTESTED",
        "method='density_matrix' takes gradients for at most {limit} atoms{why}",
        FormatError,
    ),
    Refusal(
        "TRAJ_SIZE",
        "UNTESTED",
        "gradient='trajectory' takes at most {limit} atoms; this {what} has {atoms}",
        FormatError,
    ),
    Refusal(
        "TRAJ_C64",
        "UNTESTED",
        "gradient='trajectory' is tested on CPU only, in complex128: precision='single' is "
        "refused; fix: precision='auto' or 'double'",
        FormatError,
    ),
    Refusal(
        "ENG_CPU",
        "UNTESTED",
        "{what} is tested on CPU only, not on {device}; fix: run it on the CPU (device='cpu')",
        FormatError,
        alternative="device='cpu'",
    ),
    Refusal(
        "DM_C64",
        "NOT_IMPLEMENTED",
        "method='density_matrix' runs in complex128 only (complex64 is untested)",
        FormatError,
        alternative="precision='auto' or 'double'",
    ),
    Refusal("DM_OPTIONS", "NOT_IMPLEMENTED", "{why}", FormatError),
    Refusal(
        "TRAJ_ORDER4",
        "NOT_IMPLEMENTED",
        "gradient='trajectory' records and replays Strang only (order 2): order=4 is refused; "
        "fix: order=2, or neither n_sub nor order",
        FormatError,
    ),
    Refusal("TRAJ_SCOPE", "NOT_IMPLEMENTED", "gradient='trajectory' {why}", FormatError),
    Refusal(
        "TRAJ_CHUNK",
        "NOT_IMPLEMENTED",
        "gradient='trajectory' runs its {total} trajectories in one chunk, and they'd need "
        "{chunks} here (memory); fix: fewer trajectories=, fewer atoms, or a larger max_memory",
        FormatError,
    ),
    Refusal(
        "TRAJ_DEFERRAL",
        "NOT_IMPLEMENTED",
        "gradient='trajectory': a trajectory was due a jump with nothing in r (it keeps its "
        "clock for a later cell: the deferral rule), whose probability the replay doesn't "
        "model; this run is refused (a measure-zero event for a state that depends on the "
        "parameters)",
        FormatError,
    ),
    Refusal(
        "ENG_KRYLOV_GRAD",
        "NOT_IMPLEMENTED",
        "krylov is forward-only in this version; inputs that require grad need 'split' (or "
        "method='auto', which picks it)",
        FormatError,
        alternative="method='split'",
    ),
    Refusal(
        "ENG_OPEN",
        "NOT_IMPLEMENTED",
        "{why}",
        FormatError,
        alternative="method='split' (or 'auto') on backend 'auto', 'torch-kron' or 'torch-ref'",
    ),
    Refusal(
        "NOISE_HW_GRAD",
        "NOT_IMPLEMENTED",
        "{why}",
        FormatError,
        alternative="one of those, or noise='device'",
    ),
    Refusal("API_STATE_NOISE", "NOT_IMPLEMENTED", "{why}", FormatError),
    Refusal(
        "API_MPS",
        "NOT_IMPLEMENTED",
        "the emulator doesn't run on 'mps': it has no complex128",
        FormatError,
        alternative="device='cpu' or 'cuda'",
    ),
    Refusal(
        "ENG_TOL_FLOOR",
        "INVALID",
        "tol must be at least {floor:.1e} in {dtype}, got {tol!r}",
        FormatError,
        alternative="a larger tol",
    ),
    Refusal(
        "ENG_TOL_SINGLE",
        "FAILED",
        "precision='single' can't show tol={tol!r} met: complex64's rounding over {cells} cells "
        "of {atoms} atoms is at least {floor:.2e} on any path these options allow; fix: "
        "precision='double', or a tol of at least {floor:.2e}",
        FormatError,
        measured=5.578978378950605e-05,
        rule=1e-05,
        record="sdk-0.1 results/gpu/t2.jsonl: RTX 3090, precision='single', P-a N = 14, dt 1 ns, "
        "tol 1e-5 (also 1.3514391077606991e-05 at N = 14 and 2.6608745032352665e-05 at N = 16, "
        "dt 2 ns, and 2.858860985910372e-05 at N = 18, dt 5 ns)",
    ),
    Refusal(
        "CF4_SCOPE",
        "NOT_IMPLEMENTED",
        "cells='cf4' {why}",
        FormatError,
        alternative="cells='midpoint'",
    ),
    Refusal(
        "CF4_PHASE",
        "NOT_IMPLEMENTED",
        "cells='cf4' needs the phase constant within each cell: row {row}'s phase is {early!r} "
        "and {late!r} at cell {cell}'s two Gauss points",
        FormatError,
        alternative="a PWC phase on the dt grid, or cells='midpoint'",
    ),
    Refusal(
        "ENG_CONVERGE",
        "INVALID",
        "krylov couldn't resolve cell {cell} in {pieces} pieces",
        RuntimeError,
        alternative="method='split'",
    ),
    Refusal(
        "ENG_MEMORY",
        "LIMIT",
        "{why}",
        MemoryError,
        alternative="raise max_memory=, take a smaller batch, or emulate fewer atoms",
    ),
    Refusal(
        "ENG_NSUB",
        "LIMIT",
        "tol={tol:g} needs about {n_sub} substeps per cell (the estimate is {estimate:.2e} at "
        "{at}); loosen tol, or use method='krylov' when no gradient is needed",
        FormatError,
        alternative="a larger dt or tol",
    ),
    Refusal(
        "API_NO_CUDA",
        "LIMIT",
        "device='cuda', but this torch has no CUDA device",
        CapabilityError,
        alternative="device='cpu', or install a CUDA build of torch on a machine with a GPU",
    ),
    Refusal(
        "DENSE_SIZE",
        "LIMIT",
        "dense builds {size} x {size} matrices; it's refused above {limit} atoms (this problem "
        "has {atoms})",
        FormatError,
        alternative="method='split'",
    ),
    Refusal(
        "PROBS_LARGE",
        "LIMIT",
        "probabilities for {batch} row(s) of {atoms} atoms take {gib:.1f} GiB, above the "
        "{limit} GiB limit",
        MemoryError,
        alternative="pass allow_large=True, or ask for density(), correlation() or "
        "projector(...) instead",
    ),
    # --- space="tensor" (Stage 8.2, contracts B2): every code hard in v0.1 ---------------
    Refusal(
        "TN_REGISTER",
        "NOT_IMPLEMENTED",
        "space='tensor' runs a chain of atoms 4.8 µm apart (each within 0.01 µm of "
        "Register.chain(n, 4.8)'s place, after a translation) with C6 = 5420158.53: {why}",
        CapabilityError,
        alternative="space='full'",
    ),
    Refusal(
        "TN_SIZE",
        "UNTESTED",
        "space='tensor' runs only the chain lengths that were tested ({tested}); this chain has "
        "{n} atoms",
        CapabilityError,
        held=TENSOR_HELD,
        record="the tested lengths are listed in Claims and limits",
    ),
    Refusal("TN_PROGRAM", "NOT_IMPLEMENTED", "{where}{why}", CapabilityError),
    Refusal(
        "TN_DRIVE",
        "NOT_IMPLEMENTED",
        "{where}space='tensor' runs a global drive with φ = 0: {why}",
        CapabilityError,
        alternative="space='full'",
    ),
    Refusal(
        "TN_LEVEL",
        "NOT_IMPLEMENTED",
        "space='tensor' returns density() and correlation() in expectation only, not {what}",
        FormatError,
        alternative="space='full'",
    ),
    Refusal("TN_GRAD", "UNTESTED", "{why}", CapabilityError, held=TENSOR_HELD),
    Refusal(
        "TN_BOND",
        "UNTESTED",
        "space='tensor' was tested at bond_dim {tested}, not {bond_dim!r}",
        FormatError,
        held=TENSOR_HELD,
    ),
    Refusal(
        "TN_DT",
        "UNTESTED",
        "space='tensor' runs on 20 ns cells, as tested; dt must be None or 0.02, not {dt!r}",
        FormatError,
        held=TENSOR_HELD,
    ),
    Refusal(
        "TN_DEVICE",
        "NOT_IMPLEMENTED",
        "space='tensor' runs on the CPU only, not on {device}",
        CapabilityError,
        alternative="device='cpu'",
    ),
    Refusal(
        "TN_PRECISION",
        "NOT_IMPLEMENTED",
        "space='tensor' runs in complex128 only, so not precision='single'",
        FormatError,
        alternative="precision='auto' or 'double'",
    ),
    Refusal(
        "TN_NOISE",
        "NOT_IMPLEMENTED",
        "space='tensor' runs noiseless, so not {what}",
        FormatError,
        alternative="space='full'",
    ),
    Refusal("TN_OPTIONS", "NOT_IMPLEMENTED", "space='tensor' {why}", FormatError),
    Refusal(
        "TN_PATH",
        "NOT_IMPLEMENTED",
        "space='tensor' runs only in this process, through Emulator.run, not through {where}",
        FormatError,
        alternative="run Emulator(space='tensor') here, or use space='full'",
    ),
    Refusal(
        "TN_LANCZOS",
        "INVALID",
        "space='tensor' stopped a Lanczos exponential at m = 40 with its residual estimate "
        "{residual!r}, above {limit!r} (20 times the worst recorded passing stop, "
        "3.441643285379835e-09)",
        RuntimeError,
        alternative="space='full'",
    ),
    Refusal(
        "TN_TRUNCATION",
        "INVALID",
        "space='tensor' dropped a summed weight of {weight!r} in its truncations, above w_max = "
        "{limit!r} (a diagnostic, not an error bound or estimate)",
        RuntimeError,
        alternative="space='full'",
    ),
    # --- MISUSE, registered so that the refusal names itself (contracts C2, C6) ------------
    Refusal(
        "PL_UNVERIFIED",
        "MISUSE",
        "an unverified Emulator isn't taken here: PennyLane results carry no report; use "
        "Emulator.run",
        FormatError,
    ),
    Refusal(
        "GE_UNVERIFIED",
        "MISUSE",
        "an unverified Emulator isn't taken here: a GradientEstimate carries no report; use "
        "Emulator.run",
        FormatError,
    ),
    # --- the digital path (Stage 8.1a) ------------------------------------------------
    Refusal(
        "DIGITAL_SIZE",
        "LIMIT",
        "{n} qubits: the digital path runs at most {limit} (every size from 1 to {limit} is "
        "tested)",
        CapabilityError,
        alternative="a register of at most 16 atoms",
    ),
    Refusal(
        "DIGITAL_MIDCIRCUIT",
        "NOT_IMPLEMENTED",
        "{why}: the digital path takes terminal measurements only, one per qubit, with no reset "
        "and no control flow",
        CapabilityError,
        alternative="measure each qubit once, after its last gate",
    ),
    Refusal(
        "DIGITAL_GATE",
        "NOT_IMPLEMENTED",
        "{where}: {what}",
        CapabilityError,
        alternative="transpile with cosmiq.qiskit.target(device, register)",
    ),
    Refusal(
        "DIGITAL_RANGE",
        "INVALID",
        "{why}",
        CapabilityError,
        alternative="transpile with cosmiq.qiskit.target(device, register)",
    ),
    Refusal(
        "DIGITAL_PARAM_EXPR",
        "NOT_IMPLEMENTED",
        "{where}: the angle {expression} isn't an affine function of the parameters (a real "
        "Σ aₖθₖ + b)",
        CapabilityError,
        alternative="write the angle as Σ aₖθₖ + b, or bind the parameters first",
    ),
    Refusal(
        "DIGITAL_DEVICE",
        "NOT_IMPLEMENTED",
        "device {device} has no digital profile (profiles: {available})",
        CapabilityError,
        alternative="device='cosmiq-ref-1' or 'cosmiq-ref-1-ideal'",
    ),
    # --- the digital path, remote (Stage 8.1b) ----------------------------------------
    Refusal(
        "DIGITAL_TARGET",
        "NOT_IMPLEMENTED",
        "a session on {target}: digital jobs run on the virtual QPU (a vqpu:* session) or in "
        "cq.remote.local(), not on an emu:* box",
        CapabilityError,
        alternative="cq.remote.session('vqpu:cosmiq-ref-1') or cq.remote.local()",
    ),
    # --- the algorithm library (Stage 8.3) --------------------------------------------
    Refusal(
        "LIB_MARGIN",
        "INVALID",
        "{what}: atoms {i} and {j} are {distance:.3f} µm apart, so V = {v:.4g} rad/µs, which "
        "is {ratio:.4g} Ω at Ω = {omega:.6g} rad/µs; {rule}",
        CapabilityError,
        alternative="a spacing where every edge has V >= 2.5 Ω and every non-edge V <= 0.5 Ω",
    ),
    Refusal(
        "LIB_SIZE",
        "LIMIT",
        "{what} on {n} vertices: the exact enumeration runs at most {limit}",
        CapabilityError,
        alternative="a graph of at most 24 vertices",
    ),
    Refusal(
        "LIB_CZ_GRAPH",
        "NOT_IMPLEMENTED",
        "{what} couples qubits {i} and {j}, which aren't a CZ pair of the register (pairs: "
        "{pairs}); the library builds maps on the CZ graph only, with no SWAPs",
        CapabilityError,
        alternative="interactions on the register's CZ pairs only",
    ),
    # --- QEC (Stage 8.4) --------------------------------------------------------------
    Refusal(
        "QEC_CODE",
        "NOT_IMPLEMENTED",
        "code {name} isn't built in or registered (codes: {available})",
        CapabilityError,
        alternative="code='surface' or 'repetition', or qec.register_code(name, factory)",
    ),
    Refusal(
        "QEC_DISTANCE",
        "LIMIT",
        "{name} at d={d}, rounds={rounds}: the built-in codes are tested at d = 3 and 5 with "
        "rounds = d only",
        CapabilityError,
        alternative="d=3 or d=5, with rounds = d",
    ),
    Refusal(
        "QEC_CALIBRATION",
        "NOT_IMPLEMENTED",
        "device {device} has no calibration value {key}, which qec.noise_from_device maps "
        "(qec.DEVICE_MAPPING); a missing value is never taken as 0",
        CapabilityError,
        alternative="build qec.Noise(...) yourself",
    ),
)

REFUSALS: Mapping[str, Refusal] = MappingProxyType({r.code: r for r in _TABLE})
"""Every registered refusal, by code (contracts C3)."""


@dataclass(frozen=True)
class Hit:
    """One refusal met by one call: its code, and the fields its message is filled with."""

    code: str
    detail: Mapping[str, object]


def line(hit: Hit, *, flagged: bool = False) -> str:
    """The hit's line: `[CODE] <message>`, the measured value against the rule (FAILED), the fix
    (a hard kind: the registry's alternative, or the site's own `fix=` detail where the
    registry's doesn't apply there), and with `flagged` (through an unverified emulator) why a
    held code is held."""
    refusal = REFUSALS[hit.code]
    text = f"[{refusal.code}] {refusal.message.format(**hit.detail)}"
    if refusal.kind == "FAILED":
        text += f": measured {refusal.measured!r} against the rule {refusal.rule!r}"
    fix = hit.detail.get("fix", refusal.alternative)
    if refusal.kind in HARD_KINDS and fix:
        text += f"; fix: {fix}"
    if refusal.held and flagged:
        text += f"; {refusal.held}"
    return text


def _codes(hits: Sequence[Hit]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(hit.code for hit in hits))


class Refused(Exception):  # noqa: N818 (the contract's names, contracts C1)
    """The refusal errors' common base (`CapabilityRefusal`, `FormatRefusal`, `MemoryRefusal`,
    `RuntimeRefusal`): what every one carries."""

    codes: tuple[str, ...] = ()
    """The codes, in hit order, without duplicates."""
    refusals: tuple[Refusal, ...] = ()
    hits: tuple[Hit, ...] = ()
    _flagged: bool = False
    _extra: tuple[str, ...] = ()

    def _fill(self, hits: Sequence[Hit], flagged: bool, extra: Sequence[str] = ()) -> None:
        self.hits = tuple(hits)
        self.codes = _codes(hits)
        self.refusals = tuple(REFUSALS[code] for code in self.codes)
        self._flagged, self._extra = flagged, tuple(extra)
        lines = list(dict.fromkeys(line(hit, flagged=flagged) for hit in self.hits))
        hard = [code for code in self.codes if not REFUSALS[code].bypassable]
        if flagged and hard:
            lines.append(f"{NOT_BYPASSABLE}: {', '.join(hard)}")
        self.args = ("\n".join([*lines, *self._extra]),)

    def _flag(self) -> None:
        """Raised through an unverified emulator: name what it can't open."""
        self._fill(self.hits, True, self._extra)

    def _add(self, text: str) -> None:
        """One more line at the end."""
        self._fill(self.hits, self._flagged, (*self._extra, text))


class CapabilityRefusal(CapabilityError, Refused):  # noqa: N818
    """A registered refusal that sites raised as CapabilityError."""


class FormatRefusal(FormatError, Refused):  # noqa: N818
    """A registered refusal that sites raised as FormatError."""


class MemoryRefusal(CosmiqError, MemoryError, Refused):  # noqa: N818
    """A registered refusal that sites raised as MemoryError (a LIMIT)."""


class RuntimeRefusal(CosmiqError, RuntimeError, Refused):  # noqa: N818
    """A registered refusal that sites raised as RuntimeError."""


_CLASSES: Mapping[type[Exception], type[Refused]] = MappingProxyType(
    {
        CapabilityError: CapabilityRefusal,
        FormatError: FormatRefusal,
        MemoryError: MemoryRefusal,
        RuntimeError: RuntimeRefusal,
    }
)


def _error(hits: Sequence[Hit], flagged: bool) -> Refused:
    """The error for these hits: the type of the first hard one's `raises`, else the first's."""
    first = next((h for h in hits if not REFUSALS[h.code].bypassable), hits[0])
    error = _CLASSES[REFUSALS[first.code].raises]()
    error._fill(hits, flagged)
    return error


def _hit(code: str, detail: Mapping[str, object]) -> Hit:
    return Hit(code, dict(detail))  # a plain dict, so the error pickles


class Checks:
    """One call's pre-run checks (contracts C1; 6c-2 §1.1): bypassable hits are recorded, and
    `close` raises them, or returns them when the emulator is unverified.

    `eager` (the full space's, 6c-2 audit M1): a strict `Checks` raises a bypassable hit at
    once, with the type and text `refuse` gives it, so a strict call stops where it stopped
    before 6c-2. An unverified one records it either way. `space="blockade"` keeps
    `eager=False`: every hit first, then one error at `close`."""

    def __init__(self, allow_unverified: bool, eager: bool = False) -> None:
        self._allow = bool(allow_unverified)
        self._eager = bool(eager)
        self._hits: list[Hit] = []
        self._closed = False

    def hit(self, code: str, **detail: object) -> None:
        """Records a bypassable code (the site then continues), or raises at once for a hard
        one, listing it first and then every hit recorded so far. An eager strict `Checks`
        raises a bypassable one at once too, alone."""
        if not REFUSALS[code].bypassable:
            self.fail(code, **detail)
        self._open()
        if self._eager and not self._allow:
            raise _error([_hit(code, detail)], False)
        self._hits.append(_hit(code, detail))

    def fail(self, code: str, **detail: object) -> NoReturn:
        """`hit` for a code that is never bypassable: raises at once."""
        self._open()
        if REFUSALS[code].bypassable:
            raise RuntimeError(f"internal: {code} is bypassable; it goes through Checks.hit")
        raise _error([_hit(code, detail), *self._hits], self._allow)

    def replay(self, hits: Sequence[Hit]) -> None:
        """`hit` once for each of `hits`, in order: the construction's stored hits, replayed
        into each call (6c-2 §1.4)."""
        for stored in hits:
            self.hit(stored.code, **stored.detail)

    def recorded(self) -> tuple[Hit, ...]:
        """The hits recorded so far, before or after `close`."""
        return tuple(self._hits)

    def close(self) -> tuple[Hit, ...]:
        """No hits: (). Hits: one error listing them all, or, when the emulator is unverified,
        the hits (the warning and the count come later, contracts C5.2)."""
        self._open()
        self._closed = True
        hits = tuple(self._hits)
        if hits and not self._allow:
            raise _error(hits, False)
        return hits

    def _open(self) -> None:
        if self._closed:
            raise RuntimeError("internal: check after close")


@dataclass(frozen=True)
class Accepted:
    """The engine's gate (6c-2 §1.1): the codes one call bypassed, never the flag. The front
    end builds it from `Checks.close()`'s return; the engine re-checks every one of its sites
    against it, so a hit the front end missed still refuses."""

    codes: frozenset[str] = frozenset()

    @classmethod
    def of(cls, hits: Sequence[Hit]) -> "Accepted":
        """The codes of `hits` (`Checks.close()`'s return)."""
        return cls(frozenset(hit.code for hit in hits))

    def hit(self, code: str, **detail: object) -> None:
        """Returns for a code this call bypassed; raises any other as `refuse` would. A held or
        hard code raises even when the set holds it (6c-2 audit m1): the set is trusted only
        for codes `unverified=` can open."""
        if code in self.codes and REFUSALS[code].bypassable:
            return
        raise _error([_hit(code, detail)], False)


STRICT = Accepted()
"""The engine's default gate: it accepts nothing, so a direct engine call refuses as before
6c-2."""

Gate = Checks | Accepted
"""What a check site of the five full-space codes takes (6c-2 §1.1): the call's `Checks` in the
front end, an `Accepted` in the engine."""


def refuse(code: str, **detail: object) -> NoReturn:
    """Raises a hard code where no `Checks` collects (construction, the engines, a backward
    pass). Never a bypassable code."""
    if REFUSALS[code].bypassable:
        raise RuntimeError(f"internal: {code} is bypassable; refuse() raises hard codes only")
    raise _error([_hit(code, detail)], False)


@contextlib.contextmanager
def through(unverified: bool) -> Iterator[None]:
    """Around an unverified emulator's construction and calls: a refusal raised inside names
    the codes `unverified=` can't open (held ones with why)."""
    try:
        yield
    except Refused as error:
        if unverified:
            error._flag()
        raise


class UnverifiedWarning(UserWarning):
    """A call through `Emulator(..., unverified="reason")` bypassed at least one refusal:
    no accuracy claim applies to its result.

    - `codes`, `refusals`, `hits`: what it bypassed;
    - `reason`: the emulator's `unverified`;
    - `site`: "file:line" where the emulator was built."""

    def __init__(
        self, message: str = "", *, hits: Sequence[Hit] = (), reason: str = "", site: str = ""
    ) -> None:
        self.hits = tuple(hits)
        self.codes = _codes(self.hits)
        self.refusals = tuple(REFUSALS[code] for code in self.codes)
        self.reason = reason
        self.site = site
        if not message:
            count = len(self.codes)
            message = "\n".join(
                [
                    f"unverified run ({reason}; emulator built at {site}): {count} "
                    f"refusal{'s' if count != 1 else ''} bypassed",
                    *dict.fromkeys(line(hit) for hit in self.hits),
                    "no accuracy claim applies to this result",
                ]
            )
        super().__init__(message)
