"""Emulator (WP6, agent B; plan §4.1, §4.2, §4.9, §5): run a schedule and get its final state,
expectation values and shots, with gradients back to the program's parameters.

A run:
1. finds the device (the schedule's target, or `spec=`) and samples the schedule on its cells:
   the device clock, or a finer `dt=` (`Schedule.sample`); under `cells="cf4"`, at each cell's
   two Gauss points, blended into two sub-cells of dt/2 (`_cells`);
2. draws the noise of every (row, trajectory) (`_noise`);
3. builds the engine's `Problem` chunk by chunk, sized with `memory_estimate`, and evolves it;
   a gradient run in more than one chunk checkpoints each one;
4. reduces each chunk's states to the observables in float64 (`_observables`) and samples its
   shots (`_sampling`);
5. averages the observables over the trajectories.
"""

import contextlib
import dataclasses
import math
import numbers
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import torch

from cosmiq._errors import Accepted, Checks, FormatError, Hit, Refused, refuse, through
from cosmiq._schedule import Samples, Schedule, _gauss
from cosmiq._wire import CHANNEL_ORDER, ScheduleData
from cosmiq.devices._registry import cached
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import (
    _blockade_api,
    _cells,
    _density,
    _engine,
    _hardware,
    _memory,
    _noise,
    _precision,
    _provenance,
    _sampling,
    _tensor_api,
    _trajectory,
)
from cosmiq.emulator._contracts import (
    Backend,
    EngineInfo,
    EngineOptions,
    Gradient,
    Method,
    Precision,
    Problem,
)
from cosmiq.emulator._noise import Draws, NoiseModel, Value
from cosmiq.emulator._observables import (
    Observable,
    Readout,
    block_bytes,
    kept_bits_bytes,
    prepare,
    refuse_large,
)
from cosmiq.emulator._precision import storage_dtype
from cosmiq.emulator._report import UNVERIFIED_NOTE, EmulationReport
from cosmiq.results import Shots

K_DEFAULT = 100
"""Trajectories per row in expectation mode, unless `trajectories=` says otherwise."""
K_MAX = 1000
"""Shot mode: one trajectory per shot up to this many, then several shots per trajectory."""
FRONT_END_ARRAYS = 2
"""float64 [D] arrays per trajectory the observables and shots hold: |ψ|² and a temporary
(the sampling's cumulative sum). Added to the engine's estimate when chunking."""
READ_ARRAYS = 3
"""More [D] arrays per trajectory while the read distribution is built (`probabilities()`,
`projector`, `diagonal`): the last one, the next one and its two halves."""
GRAD_ARRAYS = 1
"""With a gradient, [D] float64 arrays per trajectory for each of `density()` and
`correlation()`: |ψ|²'s cotangent from its bit blocks (`_observables._Transposed`), which
autograd holds until both are summed."""
NORM_TOLERANCE = 1e-5
"""How far from 1 a row of `initial=` may be: loose enough for a complex64 state that went
through a few gates, tight enough to catch one that was never normalised."""

_METHODS = ("auto", "split", "krylov", "dense", "density_matrix")
_BACKENDS = ("auto", "torch-ref", "torch-kron", "triton", "rust")
_PRECISIONS = ("auto", "single", "double")
_GRADIENTS = ("auto", "adjoint", "checkpoint", "none", "trajectory")
_SPACES = ("full", "blockade", "tensor")

Noise = Literal["device", "hardware"] | NoiseModel | None

FORWARD_ONLY = (
    "noise='hardware' (T2, ramps, mid-sequence loss) takes gradients only under"
    f" method='density_matrix' (exact, at most {_density.GRADIENT_ATOMS} atoms) or"
    f" gradient='trajectory' (experimental, at most {_trajectory.MAX_ATOMS} atoms)"
)
"""NOISE_HW_GRAD's text at the front end (its fix: one of those, or noise='device')."""
TRAJECTORY_DOUBLE = "precision auto: complex128 (the trajectory gradient's tested precision)"
"""The note of a trajectory gradient off the CPU under precision="auto": there
it runs in complex128, never in the complex64 "auto" would pick on CUDA (TRAJ_C64's untested
case). Only a call that bypassed ENG_CPU gets there."""


CF4_NOTE = "cells cf4: two Gauss-point sub-cells of dt/2 per cell"
"""The report's note of a `cells="cf4"` run (contracts §2.1): its `dt` and `n_cells` are the
user's; the engine ran twice as many cells, of dt/2 (its `infos` count those)."""


class EmulationResult:
    r"""What `Emulator.run` returns.

    - `state`: :math:`\psi(T)`, [B, D] complex, when the run kept it (`keep_state=True`), else
      None;
    - `probabilities()`: :math:`|\psi|^2`, or the averaged read distribution, [B, D] float64;
    - `expectations`: each observable's value by name, float64, differentiable;
    - `shots`: one `Shots` per batch row in shot mode, else None;
    - `report`: how the run was done (`EmulationReport`).
    """

    def __init__(
        self,
        state: torch.Tensor | None,
        expectations: Mapping[str, torch.Tensor],
        shots: tuple[Shots, ...] | None,
        report: EmulationReport,
        *,
        probabilities: torch.Tensor | None = None,
        samples_only: bool = False,
    ) -> None:
        self.state = state
        self.expectations = MappingProxyType(dict(expectations))
        self.shots = shots
        self.report = report
        self._probabilities = probabilities
        self._samples_only = samples_only

    def probabilities(self, *, allow_large: bool = False) -> torch.Tensor:
        r"""[B, D] float64 in `CONVENTIONS.state_order`: the `probabilities()` observable when
        the run asked for it (averaged, read through the noise), else :math:`|\psi|^2` of the kept
        state, computed now. Refused above 2 GiB unless `allow_large=True` (MemoryError)."""
        if self._samples_only:
            raise FormatError(
                "samples-only mode exposes shots only, as the hardware would; fix: use an "
                "Emulator without samples_only for probabilities"
            )
        if self._probabilities is not None:
            return self._probabilities
        if self.state is None:
            raise FormatError(
                "this run kept no state and didn't ask for probabilities; fix: run with "
                "observables=[probabilities()], or keep_state=True (noiseless runs)"
            )
        batch, size = self.state.shape
        refuse_large(batch, size.bit_length() - 1, allow_large)
        return _squared(self.state)

    def __repr__(self) -> str:
        shown = ", ".join(self.expectations) or "none"
        shots = "" if self.shots is None else f", shots={len(self.shots)} row(s)"
        state = "" if self.state is None else f", state={tuple(self.state.shape)}"
        return f"EmulationResult(expectations: {shown}{shots}{state})"


class Emulator(torch.nn.Module):
    r"""A state-vector emulator of the device a schedule targets (see the Emulator guide).

        emu = cq.Emulator()                      # CPU, complex128
        result = emu.run(program(), observables=[density()])
        result.expectations["density"]           # [B, N], differentiable

    - `device`: the torch device, or None for the schedule's own ("mps" is refused);
    - `precision`, `method`, `backend`, `gradient`, `tol`, `max_memory`: the engine's options
      (`EngineOptions`); "auto" picks, and the report says what;
    - `samples_only`: shots only, read as the analog hardware would (a lost atom reads 1);
    - `observable`: what `forward` returns, so `nn.Sequential(program, emulator)` works;
    - `space`: "full" (the :math:`2^N` state space) or "blockade", the blockade fast mode: allowed
      only on the registers, programs and observables that were tested (see Claims and
      limits), everything else refused; `blockade="kings"` blockades the diagonals of a square
      lattice; or "tensor", an MPS run by two-site TDVP, allowed only on the chains, programs
      and sizes that were tested, everything else refused.
    - `bond_dim`: space="tensor"'s bond dimension: None (the cell's tested :math:`\chi`), or that
      :math:`\chi`, 32 at :math:`N \le 12` and 64 at :math:`N = 16` (the tested values).
    - `cells`: "midpoint" (each channel at its cell's midpoint), or "cf4": each cell sampled at
      its two Gauss points and run as two sub-cells of dt/2, the fourth-order commutator-free
      Magnus step (opt-in; full space only; not with noise="hardware", the density matrix or
      the trajectory gradient; the phase constant within each cell).
    - `threads`: the CPU's intra-op threads for each run: "auto" lowers torch's count for small
      registers while no count was set by the user, and restores it afterwards; "torch" leaves
      torch's count; an int k runs at k. Full space only; CUDA runs are left alone.
    - `unverified`: None, or the reason you run past refusals for lack of evidence (see
      "Running outside the tested range" in the Emulator guide): an untested or failed cell
      then warns (`cq.UnverifiedWarning`) and runs, and its report says `verified=False`. In
      `space="blockade"`, the cells outside its table; in the full space, the density matrix
      above 12 atoms (its gradient above 10), the trajectory gradient above 6 atoms or in
      complex64, either off the CPU, and precision="single" with a tol below its rounding floor
      (ENG_TOL_SINGLE). Hard refusals stay hard, and remote sessions,
      `cq.remote.local()`, PennyLane and `cq.gradients.estimate` refuse such an emulator.
      Read-only; logged at WARNING when built and when unpickled. No accuracy claim of any kind
      applies to a result that bypassed a refusal.

    `last_report` is the report of this emulator's last successful call (`run`, `forward` or
    `vjp`), None before one or after a refused call. Shared across threads, the last writer
    wins.
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        precision: Precision = "auto",
        method: Method = "auto",
        backend: Backend = "auto",
        gradient: Gradient = "auto",
        tol: float | None = None,
        samples_only: bool = False,
        observable: Observable | None = None,
        max_memory: int | None = None,
        space: Literal["full", "blockade", "tensor"] = "full",
        blockade: Literal["kings"] | None = None,
        unverified: str | None = None,
        bond_dim: int | None = None,
        cells: Literal["midpoint", "cf4"] = "midpoint",
        threads: int | Literal["auto", "torch"] = "auto",
        reuse_control: int = 0,
    ) -> None:
        super().__init__()
        if isinstance(reuse_control, bool) or not isinstance(reuse_control, int):
            raise FormatError(f"reuse_control must be an int >= 0, not {reuse_control!r}")
        if reuse_control < 0:
            raise FormatError(f"reuse_control must be an int >= 0, not {reuse_control!r}")
        if reuse_control and space != "full":
            raise FormatError("reuse_control= is for space='full'")
        self.reuse_control = reuse_control
        """0: every call runs split's error control. k > 0: a call reuses the n_sub and order
        the last validated call chose, with no error control of its own, and every k-th
        call (and any call whose dt, cells or batch differ) validates again. For training
        loops whose parameters move a little per step; each reusing call says so in its
        report's notes."""
        self._reuse: dict[str, Any] | None = None
        reason = _reason(unverified)
        self._unverified = reason
        self._unverified_site = None if reason is None else _provenance.site()
        self._last_report: EmulationReport | None = None
        self._built_hits: tuple[Hit, ...] = ()
        with through(reason is not None):
            self.device = _torch_device(device)
            for name, value, allowed in (
                ("precision", precision, _PRECISIONS),
                ("method", method, _METHODS),
                ("backend", backend, _BACKENDS),
                ("gradient", gradient, _GRADIENTS),
                ("cells", cells, ("midpoint", "cf4")),
            ):
                if value not in allowed:
                    raise FormatError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
            if tol is not None:
                tol = _positive(tol, "tol")
            if not (threads in ("auto", "torch") or (type(threads) is int and threads >= 1)):
                raise FormatError(
                    f"threads must be 'auto', 'torch' or an int >= 1, not {threads!r}"
                )
            if not isinstance(samples_only, bool):
                raise FormatError(f"samples_only must be True or False, not {samples_only!r}")
            if observable is not None and not isinstance(observable, Observable):
                raise TypeError(
                    "observable must be an Observable (density(), ...), not "
                    f"{type(observable).__name__}"
                )
            if samples_only and observable is not None:
                raise FormatError(
                    "samples-only mode exposes shots only, so no observable; fix: drop observable="
                )
            if max_memory is not None and (
                isinstance(max_memory, bool) or not isinstance(max_memory, int) or max_memory < 1
            ):
                raise FormatError(f"max_memory is a number of bytes >= 1, not {max_memory!r}")
            self.options = EngineOptions(
                method, backend, precision, gradient, tol, max_memory, cells=cells, threads=threads
            )
            _density.check_options(self.options)
            # TRAJ_C64 (6c-2 §1.4): strict, it raises here, as before; unverified, it's stored
            # and replayed into each call, which then reports it.
            built = Checks(allow_unverified=reason is not None, eager=True)
            _trajectory.check_options(self.options, built)
            self._built_hits = built.close()
            if gradient == "trajectory" and (method in ("krylov", "dense") or backend == "triton"):
                why = (
                    "runs on method='split' (or 'auto') with backend torch-kron or torch-ref, not"
                    f" method={method!r}, backend={backend!r}"
                )
                refuse("TRAJ_SCOPE", why=why)
            if space not in _SPACES:
                raise FormatError(f"space must be one of {', '.join(_SPACES)}; got {space!r}")
            if space != "full" and threads != "auto":
                raise FormatError("threads= is for space='full'")
            if space != "full" and cells == "cf4":
                refuse("CF4_SCOPE", why=f"isn't built for space={space!r}")
            if space == "blockade":
                _blockade_api.check_options(
                    self.options, samples_only, blockade, reason is not None
                )
            elif blockade is not None:
                raise FormatError("blockade= is for space='blockade'")
            if space == "tensor":
                _tensor_api.check_options(self.options, samples_only, bond_dim)
            elif bond_dim is not None:
                raise FormatError("bond_dim= is for space='tensor'")
        self.space = space
        self.blockade = blockade
        self.bond_dim = bond_dim
        self.samples_only = samples_only
        self.observable = observable
        _provenance.built(self)

    @property
    def unverified(self) -> str | None:
        """The reason given to `unverified=`, or None: read-only."""
        return self._unverified

    @property
    def last_report(self) -> EmulationReport | None:
        """The report of this emulator's last successful `run`, `forward` or `vjp`; None
        before one, and after a refused or failed call. Shared across threads, the last
        writer wins."""
        return self._last_report

    def __getstate__(self) -> dict[str, Any]:
        """Pickling and copying leave the last call's report out (and keep the construction's
        stored hits)."""
        state = self.__dict__.copy()
        state["_last_report"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Unpickling (pickle, `torch.load` of a whole model, `copy.deepcopy`) logs an
        unverified emulator again, and starts with no report."""
        super().__setstate__(state)  # type: ignore[no-untyped-call,unused-ignore]
        self.__dict__.setdefault("_unverified", None)
        self.__dict__.setdefault("_unverified_site", None)
        self.__dict__.setdefault("_built_hits", ())  # an old pickle holds no unverified TRAJ_C64
        self.__dict__.setdefault("bond_dim", None)  # a pickle from before space="tensor"
        self._last_report = None
        _provenance.built(self, "unpickled")

    def forward(self, schedule: Schedule) -> torch.Tensor:
        """The value of `observable` (set in the constructor), [B, ...]: for
        `nn.Sequential(program, emulator)`."""
        self._last_report = None
        if self.samples_only:
            raise FormatError("samples-only mode exposes shots only, so forward() has no value")
        if self.observable is None:
            raise FormatError(
                "this Emulator has no observable for forward(); fix: Emulator(observable=density())"
            )
        return self.run(schedule, observables=[self.observable]).expectations[self.observable.name]

    def run(
        self,
        schedule: Schedule | ScheduleData,
        *,
        observables: Sequence[Observable] = (),
        shots: int | None = None,
        noise: Noise = None,
        trajectories: int | None = None,
        seed: int | None = None,
        spec: DeviceSpec | None = None,
        dt: float | None = None,
        keep_state: bool = False,
        initial: torch.Tensor | None = None,
    ) -> EmulationResult:
        r"""Evolve every batch row of `schedule` and measure it.

        - `schedule`: a targeted `Schedule` (a program's output), any schedule with `spec=`,
          or a loaded `ScheduleData` (no gradients: use `vjp`). The device's C6, clock and
          calibration come from its target, or from `spec`.
        - `dt`: the cell length in µs; the device clock by default. Every breakpoint must be
          on its grid.
        - `observables`: what to measure, in expectation (exact over K trajectories).
        - `shots`: sample this many per row (shot mode).
        - `noise`: None (ideal), "device" (every noise source in the calibration, except the
          three "hardware" adds),
          "hardware" ("device" plus T2 by quantum jumps, the ramp filter and loss during the
          sequence: forward only, on `split`), or a `NoiseModel`.
        - `trajectories`: K. Expectation mode: 100 by default. Shot mode: one per shot up to
          1,000, then shots spread over them. One whenever the noise draws nothing per
          trajectory.
        - `seed`: the root of every draw; None draws one from torch's generator, and the
          report records it.
        - `keep_state`: keep :math:`\psi(T)` in the result (noiseless runs only; not under
          `method="density_matrix"`).
        - `initial`: start from this state instead of :math:`|g\ldots g\rangle` (noiseless runs
          only): complex, :math:`[2^N]` for every row or :math:`[B, 2^N]`, in
          `CONVENTIONS.state_order`, each row of norm 1.
          Gradients flow back to it, so runs and gates chain into one torch graph.

        Through an `Emulator(..., unverified=...)`, a call that bypasses a refusal warns
        (`cq.UnverifiedWarning`) and reports `verified=False`.
        """
        self._last_report = None
        checks = self._checks()
        reused = self._reused()
        saved = self.options
        if reused is not None:
            self.options = dataclasses.replace(saved, n_sub=reused["n_sub"], order=reused["order"])
        try:
            with through(self._unverified is not None), _disclosed(checks, self.space == "full"):
                result = self._call(
                    schedule,
                    observables,
                    shots,
                    noise,
                    trajectories,
                    seed,
                    spec,
                    dt,
                    keep_state,
                    initial,
                    checks,
                )
        finally:
            self.options = saved
        self._record(result, reused)
        self._last_report = result.report
        return result

    def _reused(self) -> dict[str, Any] | None:
        """`reuse_control`'s plan for this call: the validated n_sub and order, or None."""
        state = self._reuse
        if not self.reuse_control or self.options.n_sub is not None or state is None:
            return None
        return state if state["calls"] < self.reuse_control else None

    def _record(self, result: EmulationResult, reused: dict[str, Any] | None) -> None:
        if not self.reuse_control or self.options.n_sub is not None:
            return
        report = result.report
        infos = report.infos
        dims = (report.dt, report.n_cells, report.batch_size)
        if reused is None:
            choices = {(i.n_sub, i.order) for i in infos}
            ok = infos and all(i.method == "split" for i in infos) and len(choices) == 1
            if ok:
                n_sub, order = choices.pop()
                self._reuse = {"n_sub": n_sub, "order": order, "calls": 0, "dims": dims}
            else:
                self._reuse = None
            return
        reused["calls"] += 1
        if dims != reused["dims"]:
            self._reuse = None
        note = (
            f"reuse_control={self.reuse_control}: n_sub={reused['n_sub']}, order="
            f"{reused['order']} reused from the last validated call, no error control here"
            f" (call {reused['calls']} of {self.reuse_control} before the next validation)"
        )
        result.report = dataclasses.replace(report, notes=(*report.notes, note))

    def _checks(self) -> Checks:
        """One call's `Checks`: eager in the full space, so that a strict call stops at its
        first bypassable hit."""
        return Checks(allow_unverified=self._unverified is not None, eager=self.space == "full")

    def _call(
        self,
        schedule: Schedule | ScheduleData,
        observables: Sequence[Observable],
        shots: int | None,
        noise: Noise,
        trajectories: int | None,
        seed: int | None,
        spec: DeviceSpec | None,
        dt: float | None,
        keep_state: bool,
        initial: torch.Tensor | None,
        checks: Checks,
    ) -> EmulationResult:
        """`run`'s and `vjp`'s call (6c-2 §1.3): the construction's stored hits first (§1.4),
        then the space's run, all with the call's `checks`."""
        checks.replay(self._built_hits)
        if self.space == "tensor":
            return _tensor_api.run(
                self,
                schedule,
                observables=observables,
                shots=shots,
                noise=noise,
                trajectories=trajectories,
                seed=seed,
                spec=spec,
                dt=dt,
                keep_state=keep_state,
                initial=initial,
                checks=checks,
            )
        if self.space == "blockade":
            return _blockade_api.run(
                self,
                schedule,
                observables=observables,
                shots=shots,
                noise=noise,
                trajectories=trajectories,
                seed=seed,
                spec=spec,
                dt=dt,
                keep_state=keep_state,
                initial=initial,
                checks=checks,
            )
        return self._full(
            schedule,
            observables,
            shots,
            noise,
            trajectories,
            seed,
            spec,
            dt,
            keep_state,
            initial,
            checks,
        )

    def _full(
        self,
        schedule: Schedule | ScheduleData,
        observables: Sequence[Observable],
        shots: int | None,
        noise: Noise,
        trajectories: int | None,
        seed: int | None,
        spec: DeviceSpec | None,
        dt: float | None,
        keep_state: bool,
        initial: torch.Tensor | None,
        checks: Checks,
    ) -> EmulationResult:
        """`run` in the full space: the pre-run phase's checks (6c-2 §1.3), then `_run`."""
        start = time.perf_counter()
        observables = _observables(observables)
        shots = _optional_count(shots, "shots")
        trajectories = _optional_count(trajectories, "trajectories")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0
        ):
            raise FormatError(f"seed must be a whole number >= 0, not {seed!r}")
        if not isinstance(keep_state, bool):
            raise FormatError(f"keep_state must be True or False, not {keep_state!r}")
        if self.samples_only:
            _samples_only_rules(observables, shots, keep_state)
        schedule, spec = _target(schedule, spec)
        step = spec.timing.clock_period if dt is None else _positive(dt, "dt")
        model = _model(noise, spec)
        detach = self.samples_only or self.options.gradient == "none"
        density = self.options.method == "density_matrix"
        if density and keep_state:
            why = (
                "keep_state is refused under method='density_matrix', which evolves rho, not ψ;"
                " fix: ask for observables (probabilities() reads diag(rho))"
            )
            refuse("DM_OPTIONS", why=why)
        trajectory = self.options.gradient == "trajectory"
        if trajectory:
            _trajectory_rules(model, len(schedule.register), checks)
        if model.hardware:
            _hardware_method(self.options)
            forward_only = not (density or trajectory or detach)
            if forward_only and _requires_grad(schedule, model, initial):
                refuse("NOISE_HW_GRAD", why=FORWARD_ONLY)
        if keep_state and not model.is_empty:
            why = (
                "keep_state is for noiseless runs: with noise, the state alone isn't what the "
                "device reads (draws per trajectory, then readout errors and loss); fix: drop "
                "noise=, or ask for observables (probabilities() includes the noise)"
            )
            refuse("API_STATE_NOISE", why=why)
        if initial is not None:
            initial = _initial(initial, schedule, model, self.samples_only)
        with torch.no_grad() if detach else contextlib.nullcontext():
            return self._run(
                schedule,
                spec,
                step,
                model,
                observables,
                shots,
                trajectories,
                None if seed is None else int(seed),
                keep_state,
                initial,
                start,
                checks,
            )

    def vjp(
        self,
        data: ScheduleData,
        observables: Sequence[Observable],
        cotangents: Mapping[str, Any],
        *,
        noise: Noise = None,
        trajectories: int | None = None,
        seed: int | None = None,
        spec: DeviceSpec | None = None,
        dt: float | None = None,
    ) -> torch.Tensor:
        r""":math:`\partial L/\partial\,\mathrm{slots}`, [B, n_slots] float64 on the CPU, for
        :math:`L = \sum_\mathrm{name} \sum \mathrm{cotangent} \cdot \mathrm{value}` over
        `observables`: the server side of a gradient. The client multiplies it by
        its document's Jacobian (:math:`\partial\,\mathrm{slots}/\partial\,\mathrm{parameters}`)
        to get its parameters' gradient.

        `data` is a loaded document's ScheduleData; its slots (the `free` values, in wire
        order) become leaf tensors. `cotangents` has one [B, ...] array per observable, by
        name, shaped like its value.

        Through an `Emulator(..., unverified=...)`, a call that bypasses a refusal warns
        (`cq.UnverifiedWarning`) and reports `verified=False` in `last_report`."""
        self._last_report = None
        if self.space == "tensor":
            refuse("TN_PATH", where="Emulator.vjp (the server side of a remote gradient)")
        if self.samples_only:
            raise FormatError("samples-only mode exposes no gradient, so no vjp")
        if self.options.gradient == "none":
            raise FormatError("this Emulator has gradient='none', so no vjp; fix: drop it")
        density = self.options.method == "density_matrix"
        trajectory = self.options.gradient == "trajectory"
        checks = self._checks()
        with through(self._unverified is not None), _disclosed(checks, self.space == "full"):
            if not (density or trajectory) and (
                (isinstance(noise, str) and noise == "hardware")
                or (isinstance(noise, NoiseModel) and noise.hardware)
            ):
                refuse("NOISE_HW_GRAD", why=FORWARD_ONLY)
            if not isinstance(data, ScheduleData):
                raise TypeError(
                    f"vjp needs a ScheduleData (formats.loads), not {type(data).__name__}"
                )
            if density and len(data.labels) > _density.GRADIENT_ATOMS:
                why = f", so no vjp for this document's {len(data.labels)}"
                checks.hit("DM_GRAD_SIZE", limit=_density.GRADIENT_ATOMS, why=why)
            observables = _observables(observables)
            if not observables:
                raise FormatError("vjp needs at least one observable to take the gradient of")
            if not isinstance(cotangents, Mapping):
                raise TypeError(
                    f"cotangents is a mapping of name to array, not {type(cotangents).__name__}"
                )
            names = [o.name for o in observables]
            if set(cotangents) != set(names):
                raise FormatError(
                    f"cotangents must have one entry per observable, {sorted(names)}; got "
                    f"{sorted(map(str, cotangents))}"
                )
            try:
                # The leaf slots go into the schedule inside enable_grad too, so that a call
                # under torch.no_grad() (or from a backward pass) still differentiates.
                with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
                    schedule, slots = _leaf_slots(data)
                    result = self._call(
                        schedule,
                        observables,
                        None,
                        noise,
                        trajectories,
                        seed,
                        spec,
                        dt,
                        False,
                        None,
                        checks,
                    )
                    self._last_report = result.report
                    total = slots.new_zeros(())
                    for name in names:
                        value = result.expectations[name]
                        weight = _cotangent(cotangents[name], value, name)
                        total = total + (weight * value).sum()
                    grad = None
                    if total.requires_grad:  # not when the document has no slots
                        (grad,) = torch.autograd.grad(total, [slots], allow_unused=True)
            except BaseException:  # a failure after the run leaves no report
                self._last_report = None
                raise
        return (torch.zeros_like(slots) if grad is None else grad).detach().cpu()

    def extra_repr(self) -> str:
        o = self.options
        parts = [
            f"device={None if self.device is None else str(self.device)!r}",
            f"precision={o.precision!r}",
            f"method={o.method!r}",
            f"backend={o.backend!r}",
            f"gradient={o.gradient!r}",
        ]
        if o.tol is not None:
            parts.append(f"tol={o.tol!r}")
        if self.samples_only:
            parts.append("samples_only=True")
        if self.observable is not None:
            parts.append(f"observable={self.observable.name!r}")
        if o.max_memory is not None:
            parts.append(f"max_memory={o.max_memory}")
        if self.space != "full":
            parts.append(f"space={self.space!r}")
        if self.blockade is not None:
            parts.append(f"blockade={self.blockade!r}")
        if self.bond_dim is not None:
            parts.append(f"bond_dim={self.bond_dim!r}")
        if o.cells != "midpoint":
            parts.append(f"cells={o.cells!r}")
        if o.threads != "auto":
            parts.append(f"threads={o.threads!r}")
        if self._unverified is not None:
            parts.append(f"unverified={self._unverified!r}")
        return ", ".join(parts)

    # --- the run ------------------------------------------------------------------------

    def _run(
        self,
        schedule: Schedule,
        spec: DeviceSpec,
        step: float,
        model: NoiseModel,
        observables: list[Observable],
        shots: int | None,
        trajectories: int | None,
        seed: int | None,
        keep_state: bool,
        initial: torch.Tensor | None,
        start: float,
        checks: Checks,
    ) -> EmulationResult:
        if self.options.cells == "cf4" and model.hardware:
            refuse(
                "CF4_SCOPE",
                why="isn't built for noise='hardware' (ramps, T2 and losses act per cell)",
            )
        cf4 = self.options.cells == "cf4"
        # cf4 (contracts §2.1): the problem holds two sub-cells of dt/2 per cell; the report's
        # dt and cell count stay the user's.
        samples = _cells.blend(*_gauss(schedule, step)) if cf4 else schedule.sample(step)
        device = self.device or samples.amplitude.device
        _refuse_mps(device)
        register = schedule.register
        n_atoms, batch = len(register), schedule.batch_size
        has_local = samples.local_detuning is not None
        notes: list[str] = []
        if cf4:
            notes.append(CF4_NOTE)
        density = self.options.method == "density_matrix"
        trajectory = self.options.gradient == "trajectory"

        # Under density_matrix T2 is exact: only T0, T1 and the losses draw rows.
        stochastic = model._drawn(has_local, exact_t2=density)
        default = _trajectory.TRAJECTORIES if trajectory else K_DEFAULT
        k = _trajectories(stochastic, shots, trajectories, notes, default)
        drawn = stochastic or shots is not None
        root = seed
        if root is None and drawn:
            root = int(torch.randint(0, 2**62, (1,)).item())
        weights = None if schedule.local_weights is None else np.asarray(schedule.local_weights)
        draws = _noise.draw(
            model,
            positions=register.positions,
            weights=weights,
            batch=batch,
            trajectories=k,
            root=0 if root is None else root,
        )
        cells = (
            _Cells.build(samples, draws, register.positions, device, initial, halves=True)
            if cf4
            else _Cells.build(samples, draws, register.positions, device, initial)
        )
        hardware = _Hardware.of(
            model, draws, shots, k, cells, n_cells=samples.t.shape[0], density=density
        )
        if hardware.ramp is not None:
            keep = density or trajectory  # their gradients pass through the filter
            filtered = _hardware.ramp_filter(cells.omega, step, *hardware.ramp, detach=not keep)
            cells = dataclasses.replace(cells, omega=filtered)
        if initial is not None:
            notes.append("the run started from the given state (initial=), not |g…g⟩")
        # A diagonal's function of the bits runs later, once its table is counted (M4).
        evaluators = [(o.name, o.bind(n_atoms, batch, device)) for o in observables]
        readout = (model.value("spam.false_positive"), model.value("spam.false_negative"))
        grad = torch.is_grad_enabled() and cells.requires_grad(readout)

        total = batch * k
        size = 1 << n_atoms
        varies = draws.present is not None or hardware.lost is not None
        entries = [(o.name, o.shape(n_atoms), o._weighted(varies)) for o in observables]
        held, adding = _Sums.footprint(entries, batch, k)
        full = any(o._full for o in observables)
        arrays = FRONT_END_ARRAYS + (READ_ARRAYS if full else 0)
        bit_reads = sum(o._reads_bits() for o in observables)
        if grad and bit_reads:
            arrays += GRAD_ARRAYS * bit_reads
        if grad and full and _spam_requires_grad(readout):
            arrays += n_atoms  # `Readout.mapped`: autograd keeps each site's [D] (plan B1)
        extra = (size * 8 * arrays if (evaluators or shots is not None) else 0) + adding
        if initial is not None:
            extra += size * initial.element_size()  # each chunk's rows of it
        kept = (batch * size * 16 if keep_state else 0) + held
        kept += sum(o._held_bytes(n_atoms) for o in observables)
        if bit_reads:
            kept += block_bytes(n_atoms, total)
        if grad and bit_reads:  # each one's table, kept for its backward (a single chunk)
            kept += bit_reads * kept_bits_bytes(n_atoms)
        table = max((o._table_bytes(n_atoms) for o in observables), default=0)
        n_cells = int(samples.t.shape[0]) // (2 if cf4 else 1)  # the user's cells
        if density:  # its limits name themselves before any chunk is sized (contracts §A1)
            _density.check_size(n_atoms, grad, checks)
            _engine.check_cpu(device, "method='density_matrix'", checks)
        if trajectory and grad:
            _engine.check_cpu(device, "gradient='trajectory'", checks)
        options = self.options
        if options.precision == "single" and options.tol is not None and options.method != "dense":
            cells_run = n_cells * (2 if options.cells == "cf4" else 1)
            floor = _precision.single_floor(
                n_atoms,
                cells_run,
                krylov=options.method in ("auto", "krylov") and not grad,
                per_atom=options.backend in ("torch-ref", "triton"),
            )
            if options.tol < floor:
                checks.hit(
                    "ENG_TOL_SINGLE", tol=options.tol, floor=floor, atoms=n_atoms, cells=cells_run
                )
        # The pre-run phase ends here (6c-2 §1.3): a strict call has raised at its first hit
        # (the full space's Checks is eager); an unverified one passes the engine what it hit.
        hits = checks.close()
        accepted = Accepted.of(hits)
        run_options = self.options
        if trajectory and grad:  # off the CPU, only once ENG_CPU is bypassed
            run_options = _tested_precision(run_options, device, notes)
        chunk = self._chunk(
            n_atoms,
            total,
            n_cells,
            draws.positions is None,
            grad,
            device,
            extra,
            kept,
            run_options,
            accepted,
            table,
        )
        bounds = [(r0, min(total, r0 + chunk)) for r0 in range(0, total, chunk)]
        if trajectory and grad and len(bounds) > 1:
            refuse("TRAJ_CHUNK", total=total, chunks=len(bounds))
        for _, evaluate in evaluators:
            prepare(evaluate)
        # The point of record (contracts C5.2): a call that bypassed a refusal is counted and
        # warned about here, once; a refusal from here on leaves the count as it is.
        reason = _provenance.bypassed(self, hits) if hits else None
        checkpointed = grad and len(bounds) > 1
        if len(bounds) > 1:
            notes.append(
                f"the batch ran in {len(bounds)} chunks of up to {chunk} trajectories (memory)"
            )

        infos: list[EngineInfo | None] = [None] * len(bounds)
        sums = _Sums(entries, batch, k, device)
        states: list[torch.Tensor] = []
        rows: list[list[tuple[Any, Any, Any]]] = [[] for _ in range(batch)]
        per_shot = _sampling.Readout(
            loss=_float(model.value("loss.sequence_probability")),
            false_positive=_float(readout[0]),
            false_negative=_float(readout[1]),
            samples_only=self.samples_only,
        )
        engine = _engine_options(run_options, model)
        presence = cells.present if hardware.lost is None else hardware.presence(cells.present)
        cell_dt = step / 2 if cf4 else step  # the problem's cells

        for index, (r0, r1) in enumerate(bounds):

            def piece(r0: int, r1: int, index: int = index) -> tuple[Any, ...]:
                jumps = hardware.chunk(
                    r0, r1, k, 0 if root is None else root, n_atoms, device, trajectory and grad
                )
                problem = cells.problem(r0, r1, cell_dt, spec.species.c6, jumps, density=density)
                # A checkpoint's backward recomputes this chunk, but the engine's backward
                # fills in the first forward's EngineInfo (its node's), so that one is kept.
                # The recompute takes that forward's steps (`_engine.repeat`), so it can't
                # settle on another n_sub or order where the arithmetic isn't reproducible.
                first = infos[index]
                options = engine if first is None else _engine.repeat(engine, first)
                evolution = _engine.evolve(problem, options, accepted)
                if first is None:
                    infos[index] = evolution.info
                hardware.count(jumps)
                state = evolution.state
                if not evaluators and shots is None:
                    return (state, None, ())
                p = _density.populations(state) if density else _squared(state)
                present = None if not varies else presence[r0:r1]
                # A checkpointed run keeps every chunk's graph until the backward, so its bit
                # blocks aren't kept on it (`KEEP_BITS_BYTES`).
                reading = Readout(p, n_atoms, present, *readout, keep_bits=not checkpointed)
                values = tuple(evaluate(reading) for _, evaluate in evaluators)
                score = evolution.score
                if score is not None:  # gradient="trajectory": its score-function term
                    values = tuple(
                        (_trajectory.surrogate(num, score, batch, k), weight)
                        for num, weight in values
                    )
                return (state if keep_state else None, p.detach(), values)

            if checkpointed:
                # Imported here: on some torch versions it pulls in sympy (issue #4).
                from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

                with set_checkpoint_early_stop(False):
                    state, p, values = checkpoint(
                        piece, r0, r1, use_reentrant=False, preserve_rng_state=False
                    )
            else:
                state, p, values = piece(r0, r1)
            selected = cells.rows[r0:r1]
            sums.add(selected, values)
            if keep_state:
                states.append(state)
            if shots is not None:
                for j, r in enumerate(range(r0, r1)):
                    b, t = divmod(r, k)
                    count = shots // k + (1 if t < shots % k else 0)
                    filled = None if draws.present is None else draws.present[r]
                    lost = None if hardware.lost is None else hardware.lost[r]
                    rows[b].append(
                        _sampling.sample(p[j], count, draws.seeds[r], filled, per_shot, lost)
                    )
            del p, values

        expectations, errors = sums.finish()
        if varies and any(weighted for _, _, weighted in entries):
            notes += _never_present(presence.cpu(), batch, k, register.labels)
        probability = next(
            (expectations[o.name] for o in observables if o.name == "probabilities"), None
        )
        shot_tuple = None
        if shots is not None:
            shot_tuple = tuple(
                Shots(
                    np.concatenate([labels for labels, _, _ in row]),
                    pre=np.concatenate([pre for _, pre, _ in row]),
                    post=np.concatenate([post for _, _, post in row]),
                    seed=root,
                    device=spec.device.id,
                )
                for row in rows
            )
        used, unused = _accounting(model, has_local, shots is not None, notes)
        notes += hardware.notes(batch * k)
        if trajectory:
            notes.append(
                f"{_trajectory.NOTE}: a pathwise gradient within each trajectory's jump record"
                " plus a score-function term over the records, with a leave-one-out baseline"
                f" ({k} trajectories); its variance is statistical"
            )
        if hits:
            notes.append(UNVERIFIED_NOTE)
        report = EmulationReport(
            device=spec.ref,
            torch_device=str(device),
            dt=step,
            n_cells=n_cells,
            batch_size=batch,
            trajectories=k,
            shots=shots,
            shots_per_trajectory=None if shots is None else -(-shots // k),
            effective_sample_size=None if shots is None else (k if stochastic else shots),
            noise_used=used,
            noise_unused=MappingProxyType(unused),
            standard_error=MappingProxyType(errors),
            calibration_id=model.calibration_id,
            seed=root,
            chunks=len(bounds),
            checkpointed=checkpointed,
            wall_seconds=time.perf_counter() - start,
            notes=tuple(notes),
            infos=infos,
            verified=not hits,
            bypassed=_blockade_api._codes(hits),
            reason=reason,
        )
        return EmulationResult(
            torch.cat(states) if keep_state else None,
            {} if self.samples_only else expectations,
            shot_tuple,
            report,
            probabilities=probability,
            samples_only=self.samples_only,
        )

    def _chunk(
        self,
        n_atoms: int,
        total: int,
        n_cells: int,
        shared_positions: bool,
        requires_grad: bool,
        device: torch.device,
        extra: int,
        kept: int,
        options: EngineOptions,
        gate: Accepted,
        table: int = 0,
    ) -> int:
        """The most trajectories one `evolve` may take: the engine's estimate plus `extra`
        bytes per trajectory (the observables), inside the budget less `kept` (states the
        result keeps, and what the observables hold through the run). `options` are the
        run's (the emulator's, but a trajectory gradient's precision off the CPU), and `gate`
        what the call bypassed (6c-2). `table` is what an observable builds once before the
        first chunk (a diagonal's function of the bits): refused when it doesn't fit."""
        limit = options.max_memory
        budget = (_memory.default_max_memory(device) if limit is None else limit) - kept

        def need(rows: int) -> int:
            estimate = _engine.memory_estimate(
                n_atoms,
                rows,
                shared_positions=shared_positions,
                requires_grad=requires_grad,
                options=options,
                device=device,
                n_cells=n_cells,
                gate=gate,
            )
            return estimate + rows * extra

        fix = "raise max_memory=, or emulate fewer atoms"
        if table and _memory.OVERHEAD + table > budget:
            why = (
                f"a diagonal given as a function of the bits needs the [2^{n_atoms}, "
                f"{n_atoms}] table first, about {_size(_memory.OVERHEAD + table)}, above the "
                f"{_size(max(budget, 0))} budget"
            )
            fix = "pass the diagonal's 2^N weights instead of a function, " + fix
        elif need(total) <= budget:
            return total
        elif need(1) > budget:
            # Neither density_matrix nor a trajectory gradient takes complex64, and a run the
            # estimate already took in complex64 (precision='single', or auto on CUDA) has no
            # half to gain.
            complex128 = options.method == "density_matrix" or options.gradient == "trajectory"
            halves = not complex128 and storage_dtype(options.precision, device) == torch.complex128
            single = " (precision='single' would take about half)" if halves else ""
            why = (
                f"one trajectory of {n_atoms} atoms needs about {_size(need(1))}, above the "
                f"{_size(max(budget, 0))} budget{single}"
            )
        else:
            why = ""
        if why:  # a smaller batch can't help a single trajectory, nor the table
            refuse("ENG_MEMORY", why=why, fix=fix)
        low, high = 1, total  # need(low) fits, need(high) doesn't
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if need(middle) <= budget else (low, middle)
        return low


# --- the cells --------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Cells:
    """The sampled schedule per batch row and the noise per trajectory, on the run's device:
    each chunk's Problem is built from them, so the full [B·K, n_t, N] tensors never exist."""

    omega: torch.Tensor  # [B, n_t]
    phase: torch.Tensor  # [B, n_t]
    detuning: torch.Tensor  # [B, n_t]
    local: torch.Tensor | None  # [B, n_t]
    weights: torch.Tensor | None  # [N]
    rows: torch.Tensor  # [R]
    present: torch.Tensor  # [R, N] (ones when every site is filled)
    driven: torch.Tensor | None  # [R, N]
    amplitude: torch.Tensor | None  # [R, N]
    shift: torch.Tensor | None  # [R, N]
    felt: torch.Tensor | None  # [R, N]
    positions: torch.Tensor  # [1, N, 2]
    jittered: torch.Tensor | None  # [R, N, 2]
    initial: torch.Tensor | None  # [B, D]

    @classmethod
    def build(
        cls,
        samples: Samples,
        draws: Draws,
        positions: npt.ArrayLike,
        device: torch.device,
        initial: torch.Tensor | None = None,
        *,
        halves: bool = False,
    ) -> "_Cells":
        """`halves`: the samples are cf4's sub-cells, two per cell (`_cells.blend`), so a
        negative Ω names its sub-cell."""

        def on(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.to(device)

        omega = samples.amplitude.to(device)
        negative = omega.detach() < 0
        if bool(negative.any()):
            b, cell = (int(i) for i in negative.nonzero()[0])
            place = f"cell {cell}"
            if halves:
                place = f"sub-cell {'ab'[cell % 2]} of cell {cell // 2} (cells='cf4')"
            raise FormatError(
                f"Ω is {float(omega[b, cell].detach())} rad/µs in {place} (batch row {b}), "
                "but the emulator needs Ω >= 0 (R7); fix: keep Ω >= 0, or target the program "
                "at a device, which checks it"
            )
        where = torch.tensor(np.asarray(positions), dtype=torch.float64)
        present = draws.present
        if present is None:
            present = torch.ones(len(draws.rows), where.shape[0], dtype=torch.float64)
        return cls(
            omega=omega,
            phase=samples.phase.to(device),
            detuning=samples.detuning.to(device),
            local=on(samples.local_detuning),
            weights=on(samples.local_weights),
            rows=draws.rows.to(device),
            present=present.to(device),
            driven=on(draws.driven),
            amplitude=on(draws.amplitude),
            shift=on(draws.detuning),
            felt=on(draws.weights),
            positions=where[None].to(device),
            jittered=None if draws.positions is None else draws.positions.detach().to(device),
            initial=on(initial),
        )

    def requires_grad(self, readout: tuple[Value, Value]) -> bool:
        tensors = [
            self.omega,
            self.phase,
            self.detuning,
            self.local,
            self.amplitude,
            self.shift,
            self.felt,
            self.initial,
            *readout,
        ]
        return any(isinstance(t, torch.Tensor) and t.requires_grad for t in tensors)

    def problem(
        self,
        r0: int,
        r1: int,
        dt: float,
        c6: float,
        jumps: _hardware.Trajectories | None = None,
        *,
        density: bool = False,
    ) -> Problem:
        """Rows [r0, r1)'s Problem; with `jumps` (noise="hardware"), its damping, callback and
        drive masks too, or under `density` its channels (`Problem.channels`) and drive
        masks."""
        rows = self.rows[r0:r1]
        count = self.positions.shape[1]
        omega = self.omega.index_select(0, rows)[:, :, None]
        factor = None if self.amplitude is None else self.amplitude[r0:r1]
        if self.driven is not None:
            driven = self.driven[r0:r1]
            factor = driven if factor is None else factor * driven
        omega = omega.expand(-1, -1, count) if factor is None else omega * factor[:, None, :]
        damping = boundary = channels = record = None
        if jumps is not None:
            omega = jumps.masked(omega)
            if density:
                channels = jumps.channels(omega.device)
            else:
                boundary, record = jumps.boundary, jumps.record
                damping = None if jumps.rates is None else jumps.damping(omega.device)
        detuning = self.detuning.index_select(0, rows)[:, :, None]
        if self.local is not None and self.weights is not None:
            felt = self.weights[None] if self.felt is None else self.felt[r0:r1]
            detuning = detuning + self.local.index_select(0, rows)[:, :, None] * felt[:, None, :]
        if self.shift is not None:
            detuning = detuning + self.shift[r0:r1][:, None, :]
        return Problem(
            dt=dt,
            omega=omega,
            phase=self.phase.index_select(0, rows),
            detuning=detuning.expand(-1, -1, count),
            positions=self.positions if self.jittered is None else self.jittered[r0:r1],
            c6=c6,
            initial=None if self.initial is None else self.initial.index_select(0, rows),
            damping=damping,
            boundary=boundary,
            channels=channels,
            record=record,
        )


@dataclass
class _Hardware:
    """What `noise="hardware"` adds to a run (`_hardware`): T2's rates, the ramp filter (A, τ),
    and the atoms lost during the sequence, [R, N] (None without loss); the jump counts.
    `density`: under `method="density_matrix"`, T2 and the losses' measurements are exact
    channels, and the lost atoms are drawn as in expectation mode (one shot a trajectory)."""

    rates: _hardware.Rates | None
    ramp: tuple[float, float] | None
    lost: torch.Tensor | None
    cells: int
    density: bool = False
    relaxations: int = 0
    dephasings: int = 0

    @classmethod
    def of(
        cls,
        model: NoiseModel,
        draws: Draws,
        shots: int | None,
        k: int,
        cells: "_Cells",
        *,
        n_cells: int,
        density: bool = False,
    ) -> "_Hardware":
        rates = _hardware.rates(model)
        ramp = model._ramp if model.hardware else None
        if ramp is not None and ramp[1] <= 0:
            ramp = None
        lost = None
        probability = _hardware.mid_loss(model)
        if probability > 0:
            counts = [1] * len(draws.seeds)
            # Each trajectory's shots, as `_run` samples them; density_matrix draws the lost
            # atoms as expectation mode does, whatever the shots (contracts §A1).
            if shots is not None and not density:
                counts = [shots // k + (1 if r % k < shots % k else 0) for r in range(len(counts))]
            lost = _hardware.lost_atoms(draws.seeds, counts, cells.present, probability)
        return cls(rates, ramp, lost, n_cells, density)

    def presence(self, present: torch.Tensor) -> torch.Tensor:
        """[R, N]: where an atom is read, present and not lost during the sequence."""
        lost = cast(torch.Tensor, self.lost)
        return present * (~lost).to(present.dtype).to(present.device)

    def chunk(
        self,
        r0: int,
        r1: int,
        k: int,
        root: int,
        atoms: int,
        device: torch.device,
        recording: bool = False,
    ) -> _hardware.Trajectories | None:
        """Rows [r0, r1)'s jumps and losses, or None when neither T2 nor the loss acts;
        `recording` (gradient="trajectory") keeps their record."""
        if self.rates is None and self.lost is None:
            return None
        return _hardware.Trajectories(
            range(r0, r1),
            k,
            root,
            atoms=atoms,
            cells=self.cells,
            rates=self.rates,
            lost=None if self.lost is None else self.lost[r0:r1],
            device=device,
            recording=recording,
        )

    def count(self, jumps: _hardware.Trajectories | None) -> None:
        if jumps is not None:
            self.relaxations += jumps.relaxations
            self.dephasings += jumps.dephasings

    def notes(self, total: int) -> list[str]:
        out = []
        if self.rates is not None and self.density:
            out.append(
                "noise='hardware' under method='density_matrix': T2 exact, as channels on rho "
                "(relaxation at 1/T1 to g, the g-r coherence's pure dephasing at the dephasing "
                "rate), no quantum jumps; the error estimate includes them"
            )
        elif self.rates is not None:
            out.append(
                "noise='hardware': T2 by quantum jumps (relaxation sqrt(1/T1)·|g><r|, dephasing "
                "sqrt(2·dephasing_rate)·n), first order in the cell (a jump lands at the end of "
                "the cell where its clock, the norm's decay, passes the threshold); the "
                "engine's error estimate is the noiseless discretisation's, and the jumps' part "
                "is statistical (over the "
                f"trajectories): {self.relaxations} relaxation and {self.dephasings} dephasing "
                f"jumps over {total} trajectories"
            )
        if self.ramp is not None:
            part, tau = self.ramp
            share = "" if part == 1 else f" on {part:.4g} of it (the rest passes straight)"
            out.append(
                f"ramp.*: Ω through a first-order low-pass of τ = {tau * 1000:.4g} ns{share}, "
                "averaged over each cell (noise='hardware')"
            )
        if self.lost is not None:
            measured = (
                "measured exactly (the channel |g><g|, |g><r|: its populations into g, its "
                "coherences gone)"
                if self.density
                else "measured"
            )
            out.append(
                "loss.sequence_probability (noise='hardware'): during the sequence, at a uniform "
                f"time; the atom is {measured}, put in g and its drive switched off, then reads "
                f"as lost and expectations leave it out ({int(self.lost.sum())} atom(s) lost "
                f"over {total} trajectories)"
            )
        return out


# --- reductions -------------------------------------------------------------------------------


class _Sums:
    """Running sums over trajectories, per batch row: each observable's numerator, its weight
    when it has one (empty sites left out), and, when K > 1, the detached second moments for
    the standard error. Accumulated in place: one array of each per observable."""

    def __init__(
        self,
        entries: list[tuple[str, tuple[int, ...], bool]],
        batch: int,
        k: int,
        device: torch.device,
    ) -> None:
        """`entries`: (name, the shape of one row's value, weighted)."""
        self.names = [name for name, _, _ in entries]
        self.k = k

        def zeros(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.zeros(batch, *shape, dtype=torch.float64, device=device)

        self.first = [zeros(shape) for _, shape, _ in entries]
        self.weight = [zeros(shape) if weighted else None for _, shape, weighted in entries]
        self.moments = [
            [zeros(shape) for _ in range(_moments(weighted, k))] for _, shape, weighted in entries
        ]

    @staticmethod
    def footprint(
        entries: list[tuple[str, tuple[int, ...], bool]], batch: int, k: int
    ) -> tuple[int, int]:
        """(bytes the sums hold for the whole run, bytes per trajectory while adding): the
        accumulators, and the weight and moment products of one chunk."""
        held = per_row = 0
        for _, shape, weighted in entries:
            size = math.prod(shape)
            held += batch * size * 8 * (1 + weighted + _moments(weighted, k))
            per_row += size * 8 * (weighted + _moments(weighted, k))
        return held, per_row

    def add(self, rows: torch.Tensor, values: Sequence[tuple[torch.Tensor, Any]]) -> None:
        for i, (num, weight) in enumerate(values):
            self.first[i].index_add_(0, rows, num)
            accumulated = self.weight[i]
            if accumulated is not None:
                accumulated.index_add_(0, rows, weight)
            if self.k > 1:
                plain = num.detach()
                parts = [plain * plain]
                if accumulated is not None:
                    w = weight.detach()
                    parts += [w * w, plain * w]
                for total, part in zip(self.moments[i], parts, strict=True):
                    total.index_add_(0, rows, part)

    def finish(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Each value, Σ numerator / Σ weight, and its standard error. Where the weight is 0
        (a site empty in every trajectory) the value is NaN, and its gradient stays finite:
        the division only runs where the weight isn't 0."""
        k = self.k
        values: dict[str, torch.Tensor] = {}
        errors: dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.names):
            accumulated = self.weight[i]
            if accumulated is None:  # weight 1 per trajectory
                values[name] = self.first[i] / k
                if k > 1:
                    mean = values[name].detach()
                    (squares,) = self.moments[i]
                    spread = (squares - k * mean * mean).clamp(min=0)
                    errors[name] = torch.sqrt(spread / (k * (k - 1)))
                continue
            seen = accumulated > 0
            safe = torch.where(seen, accumulated, torch.ones_like(accumulated))
            nan = torch.full_like(accumulated, math.nan)
            values[name] = torch.where(seen, self.first[i] / safe, nan)
            if k > 1:
                ratio = torch.where(seen, values[name].detach(), torch.zeros_like(nan))
                squares, weights2, cross = self.moments[i]
                spread = (squares - 2 * ratio * cross + ratio * ratio * weights2).clamp(min=0)
                error = torch.sqrt(spread / (k * (k - 1))) / (safe / k)
                errors[name] = torch.where(seen, error, nan)
        return values, errors


def _never_present(present: torch.Tensor, batch: int, k: int, labels: Sequence[str]) -> list[str]:
    """Notes naming the atoms empty in every trajectory of a row, and counting the pairs
    never present together: their densities and correlations are NaN."""
    filled = present.reshape(batch, k, -1)
    counts = filled.sum(1)
    together = torch.einsum("bki,bkj->bij", filled, filled)
    notes = []
    missing = [(b, i) for b, i in (counts == 0).nonzero().tolist()]
    if missing:
        named = [f"{labels[i]} (row {b})" for b, i in missing[:10]]
        more = f" and {len(missing) - 10} more" if len(missing) > 10 else ""
        notes.append(
            f"empty in all {k} trajectories: atom {', '.join(named)}{more}, so its densities "
            "and correlations are NaN; more trajectories, or fewer vacancies, fix it"
        )
    alone = (together == 0) & (counts[:, :, None] > 0) & (counts[:, None, :] > 0)
    pairs = int(alone.triu(1).sum())
    if pairs:
        notes.append(
            f"{pairs} pair(s) of atoms were never present together, so their correlations are NaN"
        )
    return notes


def _moments(weighted: bool, k: int) -> int:
    """How many second moments the standard error needs: Σx², and Σw², Σxw with weights."""
    if k < 2:
        return 0
    return 3 if weighted else 1


def _size(count: int) -> str:
    """Bytes for people: "1.50 GiB", "64.0 MiB"."""
    return f"{count / 2**30:.2f} GiB" if count >= 2**30 else f"{count / 2**20:.1f} MiB"


def _spam_requires_grad(readout: tuple[Value, Value]) -> bool:
    return any(isinstance(rate, torch.Tensor) and rate.requires_grad for rate in readout)


def _squared(state: torch.Tensor) -> torch.Tensor:
    """|ψ|² in float64, whatever the state's precision."""
    squared: torch.Tensor = state.real.to(torch.float64) ** 2 + state.imag.to(torch.float64) ** 2
    return squared


# --- inputs -----------------------------------------------------------------------------------


def _target(schedule: object, spec: object) -> tuple[Schedule, DeviceSpec]:
    """The schedule as a Schedule, and the spec of the device it runs on."""
    if isinstance(schedule, ScheduleData):
        schedule = Schedule.from_data(schedule)
    elif not isinstance(schedule, Schedule):
        raise TypeError(
            f"run needs a Schedule (a program's output) or a ScheduleData, not "
            f"{type(schedule).__name__}"
        )
    if spec is not None:
        if not isinstance(spec, DeviceSpec):
            raise TypeError(f"spec must be a DeviceSpec, not {type(spec).__name__}")
        if schedule.device is not None and schedule.device != spec.device.id:
            raise FormatError(
                f"this schedule targets {schedule.device!r}, but spec= is {spec.device.id!r}; "
                f"fix: drop spec=, or target the program at {spec.device.id!r}"
            )
        return schedule, spec
    if schedule.device is None:
        raise FormatError(
            "this schedule has no device, so no C6, clock or noise to run with; fix: target "
            "the program (to_target), or pass spec= (and dt=)"
        )
    try:
        return schedule, cached(schedule.device)
    except KeyError:
        raise FormatError(
            f"this schedule targets {schedule.device!r}, which isn't a bundled device; fix: "
            f"pass its DeviceSpec as spec= (program.target)"
        ) from None


def _model(noise: object, spec: DeviceSpec) -> NoiseModel:
    if noise is None:
        return NoiseModel.none()
    if isinstance(noise, NoiseModel):
        return noise
    if isinstance(noise, str) and noise == "device":
        return NoiseModel.from_spec(spec)
    if isinstance(noise, str) and noise == "hardware":
        return NoiseModel.from_spec(spec, hardware=True)
    raise FormatError(f"noise is None, 'device', 'hardware' or a NoiseModel, not {noise!r}")


def _hardware_method(options: EngineOptions) -> None:
    """`noise="hardware"` runs on split: krylov and dense refuse it."""
    if options.method in ("krylov", "dense"):
        why = (
            f"noise='hardware' runs on method='split': T2's quantum jumps make each trajectory's "
            f"evolution non-Hermitian, which {options.method} can't take"
        )
        refuse("ENG_OPEN", why=why)


def _engine_options(options: EngineOptions, model: NoiseModel) -> EngineOptions:
    """The engine's options: under `noise="hardware"`, method "auto" is split."""
    if model.hardware and options.method == "auto":
        return dataclasses.replace(options, method="split")
    return options


def _requires_grad(schedule: Schedule, model: NoiseModel, initial: object) -> bool:
    """True when a run would take a gradient: grad on, and an input requires it."""
    tensors: list[object] = [channel.values for channel in schedule.channels.values()]
    tensors += [*model.values.values(), initial]
    return torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in tensors
    )


def _observables(observables: object) -> list[Observable]:
    if isinstance(observables, Observable):
        observables = [observables]
    if not isinstance(observables, Sequence) or isinstance(observables, str):
        raise TypeError(f"observables is a list of Observables, not {type(observables).__name__}")
    chosen = list(observables)
    names: set[str] = set()
    for item in chosen:
        if not isinstance(item, Observable):
            raise TypeError(
                f"observables holds Observables (density(), ...), not {type(item).__name__}"
            )
        if item.name in names:
            raise FormatError(f"two observables are named {item.name!r}; fix: give one a name=")
        names.add(item.name)
    return chosen


def _samples_only_rules(observables: list[Observable], shots: int | None, keep: bool) -> None:
    if shots is None:
        raise FormatError("samples-only mode returns shots only; fix: pass shots=")
    if observables or keep:
        raise FormatError(
            "samples-only mode exposes no state or expectation, as on the hardware; fix: drop "
            "observables= and keep_state="
        )


def _initial(
    initial: object, schedule: Schedule, model: NoiseModel, samples_only: bool
) -> torch.Tensor:
    """`run(initial=)`, checked (Stage 3 plan, M4): a complex [B, 2^N] tensor of normalised
    rows; a [2^N] state starts every row. Ideal runs only: the noise model's vacancies and
    preparation errors are defined on |g…g⟩, and the hardware starts there too."""
    if samples_only:
        raise FormatError(
            "samples-only mode reads like the hardware, which starts every atom in g; fix: "
            "drop initial="
        )
    if not model.is_empty:
        why = (
            "initial= is for noiseless runs: vacancies and preparation errors act on |g…g⟩, "
            "not on a given state; fix: drop noise="
        )
        refuse("API_STATE_NOISE", why=why)
    if not isinstance(initial, torch.Tensor) or not initial.is_complex():
        kind = initial.dtype if isinstance(initial, torch.Tensor) else type(initial).__name__
        raise FormatError(f"initial must be a complex torch tensor, not {kind}")
    batch, size = schedule.batch_size, 1 << len(schedule.register)
    if initial.dim() == 1 and initial.shape[0] == size:
        initial = initial.expand(batch, size)
    if tuple(initial.shape) != (batch, size):
        raise FormatError(
            f"initial must be [{size}] or [{batch}, {size}] (2^N amplitudes in "
            f"CONVENTIONS.state_order, per batch row), got {list(initial.shape)}"
        )
    values = initial.detach().to(torch.complex128)
    if not bool(torch.isfinite(values).all()):
        raise FormatError("initial must be finite")
    off = (values.abs().pow(2).sum(1).sqrt() - 1).abs()
    if float(off.max()) > NORM_TOLERANCE:
        row = int(off.argmax())
        raise FormatError(
            f"every row of initial must have norm 1 (within {NORM_TOLERANCE:g}), but row {row}'s "
            f"is off by {float(off[row]):.2e}; fix: divide it by its norm"
        )
    return initial


def _trajectory_rules(model: NoiseModel, atoms: int, checks: Checks) -> None:
    """`gradient="trajectory"` (contracts §A2): only with noise="hardware" (or a NoiseModel
    with hardware=True) whose T2 or loss during the sequence acts, and N ≤ `_trajectory.MAX_ATOMS`
    (6; a hit, which `unverified=` bypasses, 6c-2, since 6c-2's follow-up fixed the replay's
    memory estimate). It's met by every call through such an emulator, forward ones too, as
    before 6c-2."""
    if not model.hardware or (_hardware.rates(model) is None and _hardware.mid_loss(model) == 0):
        why = (
            "is the gradient through noise='hardware''s quantum jumps and losses: it needs"
            " noise='hardware' (or a NoiseModel with hardware=True) with T2 or loss during the"
            " sequence"
        )
        refuse("TRAJ_SCOPE", why=why)
    if atoms > _trajectory.MAX_ATOMS:
        checks.hit("TRAJ_SIZE", limit=_trajectory.MAX_ATOMS, what="schedule", atoms=atoms)


def _tested_precision(
    options: EngineOptions, device: torch.device, notes: list[str]
) -> EngineOptions:
    """The trajectory gradient's options on `device`: off the CPU,
    precision="auto" becomes "double", with `TRAJECTORY_DOUBLE` in `notes`, so that a call
    that bypassed ENG_CPU runs in the tested complex128. CPU calls keep their options."""
    if device.type == "cpu" or options.precision != "auto":
        return options
    notes.append(TRAJECTORY_DOUBLE)
    return dataclasses.replace(options, precision="double")


@contextlib.contextmanager
def _disclosed(checks: Checks, full: bool) -> Iterator[None]:
    """Around a full-space call (6c-2 §1.3): a refusal after a bypassed hit ends with "this
    call had bypassed: <codes>", before the point of record (the call isn't counted) or after
    it (the count stands). A strict call holds no hit (its `Checks` is eager), and a plain
    error passes as it is. `space="blockade"` names its own (`_blockade_api.run`)."""
    try:
        yield
    except Refused as error:
        hits = checks.recorded()
        if full and hits:
            error._add(f"this call had bypassed: {', '.join(_blockade_api._codes(hits))}")
        raise


def _trajectories(
    stochastic: bool,
    shots: int | None,
    trajectories: int | None,
    notes: list[str],
    default: int = K_DEFAULT,
) -> int:
    if not stochastic:
        if trajectories is not None and trajectories > 1:
            notes.append(
                f"trajectories={trajectories} ignored: this noise draws nothing per "
                "trajectory, so one evolution per row is exact"
            )
        return 1
    if shots is None:
        return default if trajectories is None else trajectories
    k = min(shots, K_MAX) if trajectories is None else min(trajectories, shots)
    if k < shots:
        notes.append(
            f"{shots} shots over {k} trajectories: shots of one trajectory share its noise "
            "draws, its empty sites and preparation errors included"
        )
    return k


def _accounting(
    model: NoiseModel, has_local: bool, shot_mode: bool, notes: list[str]
) -> tuple[tuple[str, ...], dict[str, str]]:
    """The keys that acted on the run, those that didn't (and why), and the model notes."""
    used: list[str] = []
    unused = dict(model.unused)
    for key in model.values:
        if key.startswith("local.") and not has_local:
            unused[key] = "this schedule has no local detuning"
        elif key in _noise.RAMP_TIMES and not model.active(key):
            unused[key] = "1 in this noise model: no shortfall, so no filter"
        elif key != "laser.waist" and not model.active(key):
            unused[key] = "0 in this noise model"
        else:
            used.append(key)
    explained = {
        "laser.waist": "laser.waist: our model, the beam propagates along y, so "
        "Ωᵢ = Ω·exp(-xᵢ²/w²)",
        "spam.preparation_error": "spam.preparation_error: our model, a badly prepared atom "
        "isn't driven, and reads as ground",
        "laser.detuning_offset_sigma": "laser.detuning_offset_sigma: one offset per "
        "calibration snapshot (seeded by its id), the same in every run",
        "local.crosstalk": f"local.crosstalk: reaches the atoms within "
        f"{_noise.CROSSTALK_REACH:g}x the register's nearest-neighbour distance of an "
        f"addressed atom",
    }
    notes += [text for key, text in explained.items() if key in used]
    if "loss.sequence_probability" in used and not shot_mode and not model.hardware:
        notes.append(
            "loss.sequence_probability: no effect on expectation values, which leave lost "
            "atoms out (loss doesn't depend on the outcome)"
        )
    return tuple(used), unused


def _leaf_slots(data: ScheduleData) -> tuple[Schedule, torch.Tensor]:
    """The document as a Schedule whose free values are one [B, n_slots] leaf tensor's
    columns, in wire order (channel order, then index)."""
    schedule = Schedule.from_data(data)
    index = [
        (name, k)
        for name in CHANNEL_ORDER
        if name in schedule.channels
        for k, free in enumerate(schedule.channels[name].free)
        if free
    ]
    columns = [schedule.channels[name].values[:, k] for name, k in index]
    if columns:
        slots = torch.stack(columns, 1).clone().requires_grad_(True)
    else:
        slots = torch.zeros(schedule.batch_size, 0, dtype=torch.float64, requires_grad=True)
    where = {key: j for j, key in enumerate(index)}
    values = {}
    for name, channel in schedule.channels.items():
        if any(channel.free):
            parts = [
                slots[:, where[(name, k)]] if (name, k) in where else channel.values[:, k]
                for k in range(channel.values.shape[1])
            ]
            values[name] = torch.stack(parts, 1)
    return schedule._with_values(values), slots


def _cotangent(raw: Any, value: torch.Tensor, name: str) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        if raw.is_complex():
            raise FormatError(f"the cotangent of {name!r} must be real")
        tensor = raw.detach().to(torch.float64)
    else:
        if _complex(raw):
            raise FormatError(f"the cotangent of {name!r} must be real")
        try:
            tensor = torch.from_numpy(np.array(raw, dtype=np.float64))
        except (TypeError, ValueError):
            raise FormatError(f"the cotangent of {name!r} must be an array of numbers") from None
    if tuple(tensor.shape) != tuple(value.shape):
        raise FormatError(
            f"the cotangent of {name!r} has shape {tuple(tensor.shape)}, but the value has "
            f"{tuple(value.shape)}"
        )
    if not bool(torch.isfinite(tensor).all()):
        raise FormatError(f"the cotangent of {name!r} must be finite")
    return tensor.to(value.device)


def _complex(values: Any) -> bool:
    """True for complex numbers; False for anything else, ragged or not numeric (left to
    the float conversion to refuse)."""
    try:
        return bool(np.iscomplexobj(values))
    except (TypeError, ValueError):
        return False


def _reason(unverified: object) -> str | None:
    """`unverified=`: None, or a reason of 1 to 500 characters once stripped."""
    if unverified is None:
        return None
    if not isinstance(unverified, str) or not 1 <= len(unverified.strip()) <= 500:
        shown = unverified if isinstance(unverified, str) else type(unverified).__name__
        raise FormatError(
            "unverified= is the reason to run past refusals for lack of evidence: a string of "
            f"1 to 500 characters (not blank), or None; got {shown!r}"
        )
    return unverified.strip()


def _torch_device(device: object) -> torch.device | None:
    if device is None:
        return None
    if not isinstance(device, str | torch.device):
        raise TypeError(f"device is a torch device or its name, not {type(device).__name__}")
    try:
        chosen = torch.device(device)
    except RuntimeError:
        raise FormatError(f"{device!r} isn't a torch device") from None
    _refuse_mps(chosen)
    if chosen.type == "cuda" and not torch.cuda.is_available():
        refuse("API_NO_CUDA")
    return chosen


def _refuse_mps(device: torch.device) -> None:
    if device.type == "mps":
        refuse("API_MPS")


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise FormatError(f"{name} must be a number, not {type(value).__name__}")
    out = float(value)
    if not (math.isfinite(out) and out > 0):
        raise FormatError(f"{name} must be positive and finite, got {out}")
    return out


def _optional_count(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise FormatError(f"{name} must be a whole number >= 1, not {value!r}")
    return int(value)


def _float(value: Value) -> float:
    return float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
