"""Emulator (WP6, agent B; plan §4.1, §4.2, §4.9, §5): run a schedule and get its final state,
expectation values and shots, with gradients back to the program's parameters.

A run:
1. finds the device (the schedule's target, or `spec=`) and samples the schedule on its cells:
   the device clock, or a finer `dt=` (`Schedule.sample`);
2. draws the noise of every (row, trajectory) (`_noise`);
3. builds the engine's `Problem` chunk by chunk, sized with `memory_estimate`, and evolves it;
   a gradient run in more than one chunk checkpoints each one;
4. reduces each chunk's states to the observables in float64 (`_observables`) and samples its
   shots (`_sampling`);
5. averages the observables over the trajectories.
"""

import contextlib
import math
import numbers
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from cosmiq._errors import FormatError
from cosmiq._schedule import Samples, Schedule
from cosmiq._wire import CHANNEL_ORDER, ScheduleData
from cosmiq.devices._registry import cached
from cosmiq.devices._spec import DeviceSpec
from cosmiq.emulator import _engine, _memory, _noise, _sampling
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
from cosmiq.emulator._observables import Observable, Readout, refuse_large
from cosmiq.emulator._report import EmulationReport
from cosmiq.results import Shots

K_DEFAULT = 100
"""Trajectories per row in expectation mode, unless `trajectories=` says otherwise."""
K_MAX = 1000
"""Shot mode: one trajectory per shot up to this many, then several shots per trajectory."""
FRONT_END_ARRAYS = 3
"""float64 [D] arrays per trajectory the observables and shots hold: |ψ|², the read
distribution and one temporary. Added to the engine's estimate when chunking."""

_METHODS = ("auto", "split", "krylov", "dense")
_BACKENDS = ("auto", "torch-ref", "torch-kron", "triton")
_PRECISIONS = ("auto", "single", "double")
_GRADIENTS = ("auto", "adjoint", "checkpoint", "none")

Noise = Literal["device"] | NoiseModel | None


class EmulationResult:
    """What `Emulator.run` returns.

    - `state`: ψ(T), [B, D] complex, when the run kept it (`keep_state=True`), else None;
    - `probabilities()`: |ψ|², or the averaged read distribution, [B, D] float64;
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
        """[B, D] float64 in `CONVENTIONS.state_order`: the `probabilities()` observable when
        the run asked for it (averaged, read through the noise), else |ψ|² of the kept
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
    """A state-vector emulator of the device a schedule targets (Stage 2, docs/emulator.md).

        emu = cq.Emulator()                      # CPU, complex128
        result = emu.run(program(), observables=[density()])
        result.expectations["density"]           # [B, N], differentiable

    - `device`: the torch device, or None for the schedule's own ("mps" is refused);
    - `precision`, `method`, `backend`, `gradient`, `tol`, `max_memory`: the engine's options
      (`EngineOptions`); "auto" picks, and the report says what;
    - `samples_only`: shots only, read as the analog hardware would (a lost atom reads 1);
    - `observable`: what `forward` returns, so `nn.Sequential(program, emulator)` works.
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
    ) -> None:
        super().__init__()
        self.device = _torch_device(device)
        for name, value, allowed in (
            ("precision", precision, _PRECISIONS),
            ("method", method, _METHODS),
            ("backend", backend, _BACKENDS),
            ("gradient", gradient, _GRADIENTS),
        ):
            if value not in allowed:
                raise FormatError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
        if tol is not None:
            tol = _positive(tol, "tol")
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
        self.options = EngineOptions(method, backend, precision, gradient, tol, max_memory)
        self.samples_only = samples_only
        self.observable = observable

    def forward(self, schedule: Schedule) -> torch.Tensor:
        """The value of `observable` (set in the constructor), [B, ...]: for
        `nn.Sequential(program, emulator)`."""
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
    ) -> EmulationResult:
        """Evolve every batch row of `schedule` and measure it.

        - `schedule`: a targeted `Schedule` (a program's output), any schedule with `spec=`,
          or a loaded `ScheduleData` (no gradients: use `vjp`). The device's C6, clock and
          calibration come from its target, or from `spec`.
        - `dt`: the cell length in µs; the device clock by default. Every breakpoint must be
          on its grid.
        - `observables`: what to measure, in expectation (exact over K trajectories).
        - `shots`: sample this many per row (shot mode).
        - `noise`: None (ideal), "device" (every Stage 2 tier of the calibration), or a
          `NoiseModel`.
        - `trajectories`: K. Expectation mode: 100 by default. Shot mode: one per shot up to
          1,000, then shots spread over them. One whenever the noise draws nothing per
          trajectory.
        - `seed`: the root of every draw; None draws one from torch's generator, and the
          report records it.
        - `keep_state`: keep ψ(T) in the result (noiseless runs only).
        """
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
        if keep_state and not model.is_empty:
            raise FormatError(
                "keep_state needs a noiseless run: every trajectory has its own state; fix: "
                "drop noise=, or ask for observables"
            )
        detach = self.samples_only or self.options.gradient == "none"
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
                start,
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
        """∂L/∂slots, [B, n_slots] float64 on the CPU, for L = Σ_name Σ cotangent·value over
        `observables` (plan §4.9): the server side of a gradient. The client multiplies it by
        its document's Jacobian (∂slots/∂parameters) to get its parameters' gradient.

        `data` is a loaded document's ScheduleData; its slots (the `free` values, in wire
        order) become leaf tensors. `cotangents` has one [B, ...] array per observable, by
        name, shaped like its value."""
        if self.samples_only:
            raise FormatError("samples-only mode exposes no gradient, so no vjp")
        if self.options.gradient == "none":
            raise FormatError("this Emulator has gradient='none', so no vjp; fix: drop it")
        if not isinstance(data, ScheduleData):
            raise TypeError(f"vjp needs a ScheduleData (formats.loads), not {type(data).__name__}")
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
        schedule, slots = _leaf_slots(data)
        with torch.enable_grad():  # type: ignore[no-untyped-call,unused-ignore]  # typed in torch >= 2.5 stubs
            result = self.run(
                schedule,
                observables=observables,
                noise=noise,
                trajectories=trajectories,
                seed=seed,
                spec=spec,
                dt=dt,
            )
            total = slots.new_zeros(())
            for name in names:
                value = result.expectations[name]
                weight = _cotangent(cotangents[name], value, name)
                total = total + (weight * value).sum()
            grad = None
            if total.requires_grad:  # not when the document has no slots
                (grad,) = torch.autograd.grad(total, [slots], allow_unused=True)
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
        start: float,
    ) -> EmulationResult:
        samples = schedule.sample(step)
        device = self.device or samples.amplitude.device
        _refuse_mps(device)
        register = schedule.register
        n_atoms, batch = len(register), schedule.batch_size
        has_local = samples.local_detuning is not None
        notes: list[str] = []

        stochastic = model.stochastic(has_local)
        k = _trajectories(stochastic, shots, trajectories, notes)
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
        cells = _Cells.build(samples, draws, register.positions, device)
        evaluators = [(o.name, o.bind(n_atoms, batch, device)) for o in observables]
        readout = (model.value("spam.false_positive"), model.value("spam.false_negative"))
        grad = torch.is_grad_enabled() and cells.requires_grad(readout)

        total = batch * k
        size = 1 << n_atoms
        extra = size * 8 * FRONT_END_ARRAYS if (evaluators or shots is not None) else 0
        kept = batch * size * 16 if keep_state else 0
        n_cells = int(samples.t.shape[0])
        chunk = self._chunk(
            n_atoms, total, n_cells, draws.positions is None, grad, device, extra, kept
        )
        bounds = [(r0, min(total, r0 + chunk)) for r0 in range(0, total, chunk)]
        checkpointed = grad and len(bounds) > 1
        if len(bounds) > 1:
            notes.append(
                f"the batch ran in {len(bounds)} chunks of up to {chunk} trajectories (memory)"
            )

        infos: list[EngineInfo | None] = [None] * len(bounds)
        sums = _Sums([(o.name, o.shape(n_atoms)) for o in observables], batch, device)
        states: list[torch.Tensor] = []
        rows: list[list[tuple[Any, Any, Any]]] = [[] for _ in range(batch)]
        per_shot = _sampling.Readout(
            loss=_float(model.value("loss.sequence_probability")),
            false_positive=_float(readout[0]),
            false_negative=_float(readout[1]),
            samples_only=self.samples_only,
        )

        for index, (r0, r1) in enumerate(bounds):

            def piece(r0: int, r1: int, index: int = index) -> tuple[Any, ...]:
                problem = cells.problem(r0, r1, step, spec.species.c6)
                evolution = _engine.evolve(problem, self.options)
                # A checkpoint's backward recomputes this chunk, but the engine's backward
                # fills in the first forward's EngineInfo (its node's), so that one is kept.
                if infos[index] is None:
                    infos[index] = evolution.info
                state = evolution.state
                if not evaluators and shots is None:
                    return (state, None, ())
                p = _squared(state)
                present = None if draws.present is None else cells.present[r0:r1]
                reading = Readout(p, n_atoms, present, *readout)
                values = tuple(evaluate(reading) for _, evaluate in evaluators)
                return (state if keep_state else None, p.detach(), values)

            if checkpointed:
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
                    rows[b].append(_sampling.sample(p[j], count, draws.seeds[r], filled, per_shot))
            del p, values

        expectations, errors = sums.finish(k)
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
    ) -> int:
        """The most trajectories one `evolve` may take: the engine's estimate plus `extra`
        bytes per trajectory (the observables), inside the budget less `kept` (states the
        result keeps)."""
        limit = self.options.max_memory
        budget = (_memory.default_max_memory(device) if limit is None else limit) - kept

        def need(rows: int) -> int:
            estimate = _engine.memory_estimate(
                n_atoms,
                rows,
                shared_positions=shared_positions,
                requires_grad=requires_grad,
                options=self.options,
                device=device,
                n_cells=n_cells,
            )
            return estimate + rows * extra

        if need(total) <= budget:
            return total
        if need(1) > budget:
            raise MemoryError(
                f"one trajectory of {n_atoms} atoms needs about {_size(need(1))}, above the "
                f"{_size(max(budget, 0))} budget; fix: raise max_memory, use "
                f"precision='single', or emulate fewer atoms"
            )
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

    @classmethod
    def build(
        cls, samples: Samples, draws: Draws, positions: npt.ArrayLike, device: torch.device
    ) -> "_Cells":
        def on(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.to(device)

        omega = samples.amplitude.to(device)
        negative = omega.detach() < 0
        if bool(negative.any()):
            b, cell = (int(i) for i in negative.nonzero()[0])
            raise FormatError(
                f"Ω is {float(omega[b, cell].detach())} rad/µs in cell {cell} (batch row {b}), "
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
            *readout,
        ]
        return any(isinstance(t, torch.Tensor) and t.requires_grad for t in tensors)

    def problem(self, r0: int, r1: int, dt: float, c6: float) -> Problem:
        rows = self.rows[r0:r1]
        count = self.positions.shape[1]
        omega = self.omega.index_select(0, rows)[:, :, None]
        factor = None if self.amplitude is None else self.amplitude[r0:r1]
        if self.driven is not None:
            driven = self.driven[r0:r1]
            factor = driven if factor is None else factor * driven
        omega = omega.expand(-1, -1, count) if factor is None else omega * factor[:, None, :]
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
        )


# --- reductions -------------------------------------------------------------------------------


class _Sums:
    """Running sums over trajectories, per batch row: each observable's numerator and weight
    (differentiable), and the detached second moments for the standard error."""

    def __init__(
        self, shapes: list[tuple[str, tuple[int, ...]]], batch: int, device: torch.device
    ) -> None:
        self.names = [name for name, _ in shapes]
        zeros = [
            torch.zeros(batch, *shape, dtype=torch.float64, device=device) for _, shape in shapes
        ]
        self.first = list(zeros)
        self.weight = list(zeros)
        self.moments = [[z, z, z] for z in zeros]

    def add(self, rows: torch.Tensor, values: Sequence[tuple[torch.Tensor, Any]]) -> None:
        for i, (num, weight) in enumerate(values):
            if weight is None:
                weight = torch.ones_like(num)
            self.first[i] = self.first[i].index_add(0, rows, num)
            self.weight[i] = self.weight[i].index_add(0, rows, weight)
            plain, w = num.detach(), weight.detach()
            parts = (plain * plain, w * w, plain * w)
            self.moments[i] = [
                old.index_add(0, rows, part)
                for old, part in zip(self.moments[i], parts, strict=True)
            ]

    def finish(self, k: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        values: dict[str, torch.Tensor] = {}
        errors: dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.names):
            value = self.first[i] / self.weight[i]
            values[name] = value
            if k > 1:
                ratio = value.detach()
                squares, weights2, cross = self.moments[i]
                spread = squares - 2 * ratio * cross + ratio * ratio * weights2
                mean_weight = self.weight[i].detach() / k
                errors[name] = torch.sqrt(spread.clamp(min=0) / (k * (k - 1))) / mean_weight
        return values, errors


def _size(count: int) -> str:
    """Bytes for people: "1.50 GiB", "64.0 MiB"."""
    return f"{count / 2**30:.2f} GiB" if count >= 2**30 else f"{count / 2**20:.1f} MiB"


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
    if noise == "device":
        return NoiseModel.from_spec(spec)
    raise FormatError(f"noise is None, 'device' or a NoiseModel, not {noise!r}")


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


def _trajectories(
    stochastic: bool, shots: int | None, trajectories: int | None, notes: list[str]
) -> int:
    if not stochastic:
        if trajectories is not None and trajectories > 1:
            notes.append(
                f"trajectories={trajectories} ignored: this noise draws nothing per "
                "trajectory, so one evolution per row is exact"
            )
        return 1
    if shots is None:
        return K_DEFAULT if trajectories is None else trajectories
    k = min(shots, K_MAX) if trajectories is None else min(trajectories, shots)
    if k < shots:
        notes.append(
            f"{shots} shots over {k} trajectories: shots of one trajectory share its noise"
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
    if "loss.sequence_probability" in used and not shot_mode:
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
        if np.iscomplexobj(raw):
            raise FormatError(f"the cotangent of {name!r} must be real")
        try:
            tensor = torch.from_numpy(np.array(raw, dtype=np.float64))
        except (TypeError, ValueError):
            raise FormatError(f"the cotangent of {name!r} must be numbers") from None
    if tuple(tensor.shape) != tuple(value.shape):
        raise FormatError(
            f"the cotangent of {name!r} has shape {tuple(tensor.shape)}, but the value has "
            f"{tuple(value.shape)}"
        )
    if not bool(torch.isfinite(tensor).all()):
        raise FormatError(f"the cotangent of {name!r} must be finite")
    return tensor.to(value.device)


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
    return chosen


def _refuse_mps(device: torch.device) -> None:
    if device.type == "mps":
        raise FormatError(
            "the emulator doesn't run on 'mps': it has no complex128 (plan §4.7); fix: "
            "device='cpu' or 'cuda'"
        )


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
