"""cosmiq's exceptions and the structured `Violation` every device check reports."""

from dataclasses import dataclass, field
from typing import Literal


class CosmiqError(Exception):
    """Base class of every error cosmiq raises on purpose."""


class FormatError(CosmiqError, ValueError):
    """A document or value that isn't valid cosmiq input (bad JSON, wrong shape, NaN)."""


class CapabilityError(CosmiqError):
    """The target can't represent what was asked (trap layouts, atom loss, ...)."""


@dataclass(frozen=True)
class Violation:
    """One broken device rule, with everything needed to understand and fix it.

    Values and limits are in cosmiq's units (µs, µm, rad/µs, rad, rad/µs²), named by `unit`.
    """

    rule: str
    """The rule id from the plan's table: "R6", "R13", "RF", ..."""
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
