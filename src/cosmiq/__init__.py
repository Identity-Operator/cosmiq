"""cosmiq: hybrid quantum-classical algorithms on neutral atoms, CPUs and GPUs."""

from typing import TYPE_CHECKING

# First, before torch: in `python -m cosmiq.remote._worker` only, an early SIGINT exits 130.
# Then torch's thread count at import (0.2.0 C1-e, `_threads_seen`).
from cosmiq import _entry, _threads_seen  # noqa: F401
from cosmiq._deprecation import CosmiqDeprecationWarning
from cosmiq._drives import Drive, GlobalDrive, LocalDetuning
from cosmiq._errors import (
    CapabilityError,
    ConstraintError,
    CosmiqError,
    FormatError,
    UnverifiedWarning,
    Violation,
)
from cosmiq._program import AnalogProgram, Bounded, bounded, program, project_
from cosmiq._register import Register
from cosmiq._schedule import Channel, Samples, Schedule, sample
from cosmiq._version import __version__
from cosmiq._waveforms import Waveform, constant, pad_to, pwc, pwl, sampled
from cosmiq._wire import ChannelData, ScheduleData

_LAZY = (
    "devices",
    "emulator",
    "export",
    "formats",
    "gradients",
    "remote",
    "results",
    "runtime",
    "units",
    "conventions",
    "digital",
    "qiskit",
    "library",
    "qec",
)
"""Subpackages loaded on first use (`cq.formats.dumps(...)`), so `import cosmiq` stays cheap."""

_LAZY_NAMES = {"Emulator": "cosmiq.emulator"}
"""Top-level names loaded from their subpackage on first use (`cq.Emulator()`)."""

if TYPE_CHECKING:  # so type checkers see the real modules behind `cq.formats` and the rest
    from cosmiq import conventions as conventions
    from cosmiq import devices as devices
    from cosmiq import digital as digital
    from cosmiq import emulator as emulator
    from cosmiq import export as export
    from cosmiq import formats as formats
    from cosmiq import gradients as gradients
    from cosmiq import library as library
    from cosmiq import qec as qec
    from cosmiq import qiskit as qiskit
    from cosmiq import remote as remote
    from cosmiq import results as results
    from cosmiq import runtime as runtime
    from cosmiq import units as units
    from cosmiq.emulator import Emulator as Emulator


def __getattr__(name: str) -> object:
    if name in _LAZY:
        import importlib

        return importlib.import_module(f"cosmiq.{name}")
    if name in _LAZY_NAMES:
        import importlib

        return getattr(importlib.import_module(_LAZY_NAMES[name]), name)
    raise AttributeError(f"module 'cosmiq' has no attribute {name!r}")


__all__ = [
    "AnalogProgram",
    "Bounded",
    "CapabilityError",
    "Channel",
    "ChannelData",
    "ConstraintError",
    "CosmiqDeprecationWarning",
    "CosmiqError",
    "Drive",
    "Emulator",
    "FormatError",
    "GlobalDrive",
    "LocalDetuning",
    "Register",
    "Samples",
    "Schedule",
    "ScheduleData",
    "UnverifiedWarning",
    "Violation",
    "Waveform",
    "__version__",
    "bounded",
    "constant",
    "pad_to",
    "program",
    "project_",
    "pwc",
    "pwl",
    "sample",
    "sampled",
]
