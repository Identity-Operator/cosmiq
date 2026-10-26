import dataclasses
import math
from typing import Any

import numpy as np
import pytest
import torch
from torch.autograd.gradcheck import gradcheck

import cosmiq as cq
from cosmiq import FormatError, Schedule
from cosmiq._wire import ScheduleData
from cosmiq.units import MHz

F64 = torch.float64
T = [0.0, 0.248, 2.752, 3.0]
PAIR = cq.Register.chain(2, spacing=6.0)


def sweep(
    omega: float | torch.Tensor = 1.5 * MHz,
    delta: float | torch.Tensor = 3.0 * MHz,
    phase: cq.Waveform | float | torch.Tensor = 0.0,
) -> cq.GlobalDrive:
    return cq.GlobalDrive(
        amplitude=cq.pwl(T, [0.0, omega, omega, 0.0]),
        detuning=cq.pwl(T, [-delta, -delta, delta, delta]),
        phase=phase,
    )


def local(weights: list[float] | None = None, depth: float = -1.0) -> cq.LocalDetuning:
    return cq.LocalDetuning(weights or [1.0, 0.0], cq.pwl([0.0, 3.0], [depth, depth]))


def test_from_drive_evaluates_every_channel_in_float64() -> None:
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep()), device="cosmiq-ref-1")
    assert list(schedule.channels) == ["amplitude", "detuning", "phase"]
    assert schedule.batch_size == 1
    assert schedule.device == "cosmiq-ref-1"
    assert schedule.local_weights is None
    assert schedule.duration == 3.0
    amplitude = schedule.channels["amplitude"]
    assert amplitude.name == "amplitude"
    assert amplitude.kind == "pwl"
    assert amplitude.times == tuple(T)
    assert amplitude.values.dtype == F64
    assert amplitude.values.shape == (1, 4)
    assert amplitude.free == (False, False, False, False)
    phase = schedule.channels["phase"]
    assert (phase.kind, phase.times, phase.free) == ("pwc", (0.0, 3.0), (False,))
    torch.testing.assert_close(phase.values, torch.zeros(1, 1, dtype=F64))


def test_from_drive_accepts_a_global_drive() -> None:
    assert Schedule.from_drive(PAIR, sweep()).device is None


def test_from_drive_checks_its_arguments() -> None:
    with pytest.raises(FormatError, match="needs a Register, got list"):
        Schedule.from_drive([(0.0, 0.0)], cq.Drive(sweep()))  # type: ignore[arg-type]
    with pytest.raises(FormatError, match="needs a Drive, got str"):
        Schedule.from_drive(PAIR, "drive")  # type: ignore[arg-type]


def test_a_tensor_phase_becomes_a_free_segment() -> None:
    phase = torch.tensor([0.1, 0.2], dtype=F64)
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(phase=phase)))
    channel = schedule.channels["phase"]
    assert channel.free == (True,)
    torch.testing.assert_close(channel.values, phase.reshape(2, 1))
    assert schedule.batch_size == 2
    assert schedule.channels["amplitude"].values.shape == (2, 4)


def test_a_pwc_phase_is_kept() -> None:
    phase = cq.pwc([0.0, 1.0, 3.0], [0.0, math.pi])
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(phase=phase)))
    assert schedule.channels["phase"].times == (0.0, 1.0, 3.0)


def test_local_detuning_adds_a_channel_and_the_weights() -> None:
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(), local()))
    assert list(schedule.channels) == ["amplitude", "detuning", "phase", "local_detuning"]
    assert schedule.local_weights == (1.0, 0.0)


def test_one_weight_per_atom() -> None:
    with pytest.raises(FormatError, match="3 weights for 2 atoms"):
        Schedule.from_drive(PAIR, cq.Drive(sweep(), local([1.0, 0.0, 0.5])))


def test_channels_must_end_together() -> None:
    drive = cq.GlobalDrive(
        amplitude=cq.pwl(T, [0.0, 1.0, 1.0, 0.0]),
        detuning=cq.pwl([0.0, 2.0], [0.0, 0.0]),
    )
    message = (
        r"\[R15\] .* amplitude at 3.0 µs, detuning at 2.0 µs. "
        r"Fix: extend the shorter ones with cq.pad_to\(waveform, 3.0\)"
    )
    with pytest.raises(FormatError, match=message):
        Schedule.from_drive(PAIR, cq.Drive(drive))
    phase = cq.pwc([0.0, 2.5], [0.0])
    with pytest.raises(FormatError, match=r"\[R15\].*phase at 2.5 µs"):
        Schedule.from_drive(PAIR, cq.Drive(sweep(phase=phase)))
    short = cq.LocalDetuning([1.0, 0.0], cq.constant(1.0, -1.0))
    with pytest.raises(FormatError, match=r"\[R15\].*local_detuning at 1.0 µs"):
        Schedule.from_drive(PAIR, cq.Drive(sweep(), short))


def test_ends_within_float_noise_meet_at_the_shortest_written_one() -> None:
    noisy = cq.sampled(0.1, [0.0] * 40)
    assert noisy.duration == 3.9000000000000004
    drive = cq.GlobalDrive(amplitude=noisy, detuning=cq.constant(3.9, 0.0), phase=0.5)
    schedule = Schedule.from_drive(PAIR, cq.Drive(drive))
    assert schedule.duration == 3.9
    assert all(c.times[-1] == 3.9 for c in schedule.channels.values())
    assert schedule.channels["amplitude"].times[:-1] == noisy.times[:-1]
    data = schedule.to_data()
    channels = dict(data.channels)
    channels["detuning"] = dataclasses.replace(channels["detuning"], times=(0.0, 3.9 + 4e-16))
    restored = Schedule.from_data(dataclasses.replace(data, channels=channels))
    assert restored.channels["detuning"].times == (0.0, 3.9)


def test_non_finite_tensor_values_name_the_channel() -> None:
    omega = torch.tensor(math.nan, dtype=F64)
    with pytest.raises(FormatError, match=r"amplitude: \[RF\] value 1 \(batch row 0\) is nan"):
        Schedule.from_drive(PAIR, cq.Drive(sweep(omega=omega)))


def test_batch_size_one_broadcasts_and_others_must_agree() -> None:
    delta = torch.tensor([1.0, 2.0, 3.0], dtype=F64)
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(delta=delta)))
    assert schedule.batch_size == 3
    amplitude = schedule.channels["amplitude"].values
    assert amplitude.shape == (3, 4)
    assert amplitude.is_contiguous()
    with pytest.raises(FormatError, match=r"different batch sizes \(amplitude 2, detuning 3"):
        Schedule.from_drive(PAIR, cq.Drive(sweep(omega=torch.ones(2, dtype=F64), delta=delta)))


def test_gradients_flow_to_parameters_and_inputs_through_the_batch() -> None:
    omega = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    x = torch.tensor([1.0, 2.0], dtype=F64, requires_grad=True)
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(omega=omega, delta=x * omega)))
    assert schedule.channels["amplitude"].free == (False, True, True, False)
    torch.autograd.backward(schedule.channels["detuning"].values[1].sum())
    assert omega.grad is not None
    assert x.grad is not None
    assert float(omega.grad) == pytest.approx(0.0)  # -2 x[1] w + 2 x[1] w
    torch.testing.assert_close(x.grad, torch.zeros(2, dtype=F64))


def test_tensors_live_where_the_parameters_are() -> None:
    p = torch.tensor(1.0, dtype=F64)
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(omega=p)))
    assert all(c.values.device == p.device for c in schedule.channels.values())


def test_channels_are_read_only() -> None:
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep()))
    with pytest.raises(TypeError):
        schedule.channels["amplitude"] = schedule.channels["detuning"]  # type: ignore[index]
    replaced = dataclasses.replace(schedule, channels=dict(schedule.channels))
    with pytest.raises(TypeError):
        replaced.channels["phase"] = schedule.channels["phase"]  # type: ignore[index]
    updated = schedule._with_values({"amplitude": torch.zeros(1, 4, dtype=F64)})
    assert float(updated.channels["amplitude"].values.abs().sum()) == 0.0


def test_schedules_compare_by_identity() -> None:
    a = Schedule.from_drive(PAIR, cq.Drive(sweep()))
    b = Schedule.from_drive(PAIR, cq.Drive(sweep()))
    assert a == a
    assert a != b
    assert a.channels["amplitude"] != b.channels["amplitude"]


def test_to_data_gives_detached_numpy_copies() -> None:
    omega = torch.nn.Parameter(torch.tensor(5.0, dtype=F64))
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(omega=omega), local()), device="dev")
    data = schedule.to_data()
    assert isinstance(data, ScheduleData)
    np.testing.assert_array_equal(data.positions, PAIR.positions)
    assert data.positions.flags.writeable
    assert data.labels == ("q0", "q1")
    assert list(data.channels) == ["amplitude", "detuning", "phase", "local_detuning"]
    amplitude = data.channels["amplitude"]
    assert isinstance(amplitude.values, np.ndarray)
    assert amplitude.values.dtype == np.float64
    np.testing.assert_array_equal(amplitude.values, [[0.0, 5.0, 5.0, 0.0]])
    assert amplitude.free == (False, True, True, False)
    amplitude.values[0, 1] = 99.0
    assert float(schedule.channels["amplitude"].values[0, 1].detach()) == 5.0
    assert data.local_weights is not None
    np.testing.assert_array_equal(data.local_weights, [1.0, 0.0])
    assert (data.device, data.batch_size, data.duration) == ("dev", 1, 3.0)
    assert Schedule.from_drive(PAIR, cq.Drive(sweep())).to_data().local_weights is None


def test_from_data_round_trips() -> None:
    omega = torch.tensor([1.0, 2.0], dtype=F64, requires_grad=True)
    original = Schedule.from_drive(PAIR, cq.Drive(sweep(omega=omega), local()), device="dev")
    restored = Schedule.from_data(original.to_data())
    assert restored.register == original.register
    assert restored.local_weights == original.local_weights
    assert (restored.device, restored.batch_size) == ("dev", 2)
    for name, channel in original.channels.items():
        back = restored.channels[name]
        assert (back.name, back.kind, back.times, back.free) == (
            channel.name,
            channel.kind,
            channel.times,
            channel.free,
        )
        assert not back.values.requires_grad
        torch.testing.assert_close(back.values, channel.values.detach())
    plain = Schedule.from_data(Schedule.from_drive(PAIR, cq.Drive(sweep())).to_data())
    assert plain.local_weights is None


def _data(**changes: Any) -> ScheduleData:
    data = Schedule.from_drive(PAIR, cq.Drive(sweep(), local())).to_data()
    return dataclasses.replace(data, **changes)


def _with_channel(channel: str, **changes: Any) -> ScheduleData:
    data = _data()
    channels = dict(data.channels)
    channels[channel] = dataclasses.replace(channels[channel], **changes)  # type: ignore[index]
    return dataclasses.replace(data, channels=channels)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_data(batch_size=0), "batch size must be a whole number >= 1, got 0"),
        (_data(batch_size=True), "batch size must be a whole number >= 1, got True"),
        (_data(local_weights=None), r"without local weights has the channels \['amplitude'"),
        (_data(positions=np.zeros((2, 3))), r"\[RD\]"),
        (_with_channel("phase", name="amplitude"), "the phase channel is malformed"),
        (_with_channel("detuning", kind="pwc"), r"\[R16\] the detuning channel must be pwl"),
        (_with_channel("phase", times=(0.0, 0.0)), r"phase: \[RT\] segment edges must increase"),
        (_with_channel("amplitude", values=[["a"] * 4]), "amplitude values are not numbers"),
        (_with_channel("amplitude", values=np.zeros((1, 3))), r"shape \(1, 4\).*got \(1, 3\)"),
        (_with_channel("amplitude", free=(False,)), "needs 4 booleans in `free`"),
        (_with_channel("amplitude", free=(0, 0, 0, 0)), "needs 4 booleans in `free`"),
        (
            _with_channel("detuning", values=np.array([[0.0, math.inf, 0.0, 0.0]])),
            r"\[RF\] detuning value 1 \(batch row 0\) is inf",
        ),
        (_with_channel("local_detuning", times=(0.0, 2.0)), r"\[R15\]"),
        (_data(local_weights=np.array(["x", "y"])), "local weights are not numbers"),
        (_data(local_weights=np.ones(3)), r"local weights must have shape \(2,\)"),
        (_data(local_weights=np.array([1.0, math.nan])), r"\[RF\] local weights must be finite"),
    ],
)
def test_from_data_runs_the_structural_checks(data: ScheduleData, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        Schedule.from_data(data)


def test_from_data_needs_schedule_data() -> None:
    with pytest.raises(FormatError, match="expected ScheduleData, got dict"):
        Schedule.from_data({})  # type: ignore[arg-type]
    channels = dict(_data().channels)
    channels["amplitude"] = "pwl"  # type: ignore[assignment]
    with pytest.raises(FormatError, match="the amplitude channel is malformed"):
        Schedule.from_data(_data(channels=channels))
    del channels["amplitude"]
    with pytest.raises(FormatError, match="with local weights has the channels"):
        Schedule.from_data(_data(channels=channels))


def test_private_with_values_replaces_channels_and_keeps_the_graph() -> None:
    omega = torch.tensor(2.0, dtype=F64, requires_grad=True)
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(omega=omega)))
    old = schedule.channels["amplitude"].values
    rounded = old + (torch.round(old) - old).detach()
    new = schedule._with_values({"amplitude": rounded.float()})
    assert new is not schedule
    assert new.register is schedule.register
    assert new.channels["detuning"] is schedule.channels["detuning"]
    assert new.channels["amplitude"].values.dtype == F64
    assert new.channels["amplitude"].free == schedule.channels["amplitude"].free
    torch.autograd.backward(new.channels["amplitude"].values.sum())
    assert omega.grad is not None
    assert float(omega.grad) == 2.0
    assert schedule.channels["amplitude"].values is old


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"local_detuning": torch.zeros(1, 2)}, "no 'local_detuning' channel"),
        ({"amplitude": torch.zeros(1, 3)}, r"shape \(1, 4\), got \(1, 3\)"),
        ({"amplitude": [[0.0] * 4]}, r"shape \(1, 4\), got <class 'list'>"),
        ({"phase": torch.tensor([[math.nan]])}, r"\[RF\] phase value 0 \(batch row 0\) is nan"),
    ],
)
def test_private_with_values_checks_shapes_and_finiteness(values: Any, message: str) -> None:
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep()))
    with pytest.raises(FormatError, match=message):
        schedule._with_values(values)


def test_sample_pwl_at_midpoints_and_pwc_exactly() -> None:
    drive = cq.GlobalDrive(
        amplitude=cq.pwl([0.0, 0.4, 0.8], [0.0, 4.0, 4.0]),
        detuning=cq.pwl([0.0, 0.8], [-8.0, 8.0]),
        phase=cq.pwc([0.0, 0.2, 0.8], [1.0, -1.0]),
    )
    flat = cq.LocalDetuning([0.5, 1.0], cq.constant(0.8, -1.0))
    schedule = Schedule.from_drive(PAIR, cq.Drive(drive, flat))
    samples = cq.sample(schedule, 0.2)
    assert samples.dt == 0.2
    torch.testing.assert_close(samples.t, torch.tensor([0.1, 0.3, 0.5, 0.7], dtype=F64))
    torch.testing.assert_close(samples.amplitude, torch.tensor([[1.0, 3.0, 4.0, 4.0]], dtype=F64))
    torch.testing.assert_close(samples.detuning, torch.tensor([[-6.0, -2.0, 2.0, 6.0]], dtype=F64))
    torch.testing.assert_close(samples.phase, torch.tensor([[1.0, -1.0, -1.0, -1.0]], dtype=F64))
    assert samples.local_detuning is not None
    torch.testing.assert_close(samples.local_detuning, torch.full((1, 4), -1.0, dtype=F64))
    assert samples.local_weights is not None
    torch.testing.assert_close(samples.local_weights, torch.tensor([0.5, 1.0], dtype=F64))
    assert samples.amplitude[0, 2].item() == 4.0  # a flat segment is exact, not a blend


def test_sample_without_local_detuning_and_through_the_method() -> None:
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(omega=torch.ones(3, dtype=F64))))
    samples = schedule.sample(0.004)
    assert samples.t.shape == (750,)
    assert samples.amplitude.shape == (3, 750)
    assert samples.phase.shape == (3, 750)
    assert samples.local_detuning is None
    assert samples.local_weights is None


@pytest.mark.parametrize(
    ("dt", "rule", "message"),
    [
        (0.004, "trapezoid", "unknown sampling rule 'trapezoid'"),
        (0.0, "midpoint", "dt must be positive"),
        ("0.004", "midpoint", "dt must be a number"),
        (0.007, "midpoint", r"duration 3.0 µs is not a whole number of dt = 0.007 µs"),
        (10.0, "midpoint", "not a whole number of dt"),
    ],
)
def test_sample_checks_the_grid(dt: Any, rule: Any, message: str) -> None:
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep()))
    with pytest.raises(FormatError, match=message):
        cq.sample(schedule, dt, rule)


def test_sample_defaults_to_the_device_clock() -> None:
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep()), device="cosmiq-ref-1")
    samples = schedule.sample()
    assert samples.dt == cq.devices.get("cosmiq-ref-1").timing.clock_period == 0.004
    assert samples.t.shape == (750,)
    assert cq.sample(schedule).dt == 0.004
    with pytest.raises(FormatError, match="no device, so no clock to sample on: pass dt="):
        Schedule.from_drive(PAIR, cq.Drive(sweep())).sample()
    with pytest.raises(FormatError, match="'test-dev' isn't a bundled device"):
        Schedule.from_drive(PAIR, cq.Drive(sweep()), device="test-dev").sample()


def test_sample_allows_float_noise_in_the_duration() -> None:
    flat = cq.GlobalDrive(amplitude=cq.constant(3.0, 1.0), detuning=cq.constant(3.0, 0.0))
    schedule = Schedule.from_drive(PAIR, cq.Drive(flat))
    assert cq.sample(schedule, 3.0 / 7).t.shape == (7,)
    # 3 * 0.1 is 0.30000000000000004: on the grid, within the tolerance.
    noisy = cq.GlobalDrive(
        amplitude=cq.pwl([0.0, 3 * 0.1, 0.6], [0.0, 1.0, 0.0]), detuning=cq.constant(0.6, 0.0)
    )
    assert cq.sample(Schedule.from_drive(PAIR, cq.Drive(noisy)), 0.1).t.shape == (6,)


@pytest.mark.parametrize(
    ("drive", "message"),
    [
        (
            sweep(),
            r"amplitude breakpoint 1 \(t = 0.248 µs\) is off the dt = 0.1 µs grid, so the cell "
            r"around it would be sampled wrong; fix: put the breakpoints on multiples of dt",
        ),
        (
            cq.GlobalDrive(
                amplitude=cq.constant(3.0, 1.0),
                detuning=cq.constant(3.0, 0.0),
                phase=cq.pwc([0.0, 1.25, 3.0], [0.0, 1.0]),
            ),
            r"phase segment edge 1 \(t = 1.25 µs\) is off the dt = 0.1 µs grid",
        ),
    ],
)
def test_sample_refuses_breakpoints_off_the_grid(drive: cq.GlobalDrive, message: str) -> None:
    # A 1 µs pulse with 0.1 µs ramps at dt = 0.25 would lose its ramps (build-sequence.md).
    with pytest.raises(FormatError, match=message):
        cq.sample(Schedule.from_drive(PAIR, cq.Drive(drive)), 0.1)


def test_gradcheck_through_sampling_and_batched_indexing() -> None:
    times = [0.0, 0.3, 0.55, 1.0]

    def sampled(
        x: torch.Tensor, omega: torch.Tensor, phi: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        drive = cq.GlobalDrive(
            amplitude=cq.pwl(times, [0.0, omega * x, omega.exp(), 0.0]),
            detuning=cq.pwl(times, [x, omega, x * x, -x]),
            phase=cq.pwc([0.0, 0.5, 1.0], [phi, x * phi]),
        )
        local_detuning = cq.LocalDetuning([1.0, 0.5], cq.pwl([0.0, 1.0], [-omega, -x]))
        samples = Schedule.from_drive(PAIR, cq.Drive(drive, local_detuning)).sample(0.05)
        assert samples.local_detuning is not None
        return samples.amplitude, samples.detuning, samples.phase, samples.local_detuning

    x = torch.tensor([0.4, -1.1, 0.9], dtype=F64, requires_grad=True)
    omega = torch.tensor(0.8, dtype=F64, requires_grad=True)
    phi = torch.tensor(-0.3, dtype=F64, requires_grad=True)
    assert gradcheck(sampled, (x, omega, phi))


def test_str_shows_the_register_and_breakpoints_in_both_units() -> None:
    omega = torch.tensor(1.5 * MHz, dtype=F64)
    schedule = Schedule.from_drive(PAIR, cq.Drive(sweep(omega=omega)), device="cosmiq-ref-1")
    assert str(schedule) == "\n".join(
        [
            "Schedule for cosmiq-ref-1: 2 atoms, 3 µs, batch size 1",
            "register (µm):",
            "  q0  (-3.000, 0.000)",
            "  q1  (3.000, 0.000)",
            "amplitude (pwl, rad/µs):",
            "    t = 0.0000  0.000 rad/µs (2π·0.000 MHz)",
            "  * t = 0.2480  9.425 rad/µs (2π·1.500 MHz)",
            "  * t = 2.7520  9.425 rad/µs (2π·1.500 MHz)",
            "    t = 3.0000  0.000 rad/µs (2π·0.000 MHz)",
            "detuning (pwl, rad/µs):",
            "    t = 0.0000  -18.850 rad/µs (-2π·3.000 MHz)",
            "    t = 0.2480  -18.850 rad/µs (-2π·3.000 MHz)",
            "    t = 2.7520  18.850 rad/µs (2π·3.000 MHz)",
            "    t = 3.0000  18.850 rad/µs (2π·3.000 MHz)",
            "phase (pwc, rad):",
            "    [0.0000, 3.0000)  0 rad",
            "* depends on parameters or inputs",
        ]
    )


def test_str_of_a_fixed_single_atom_schedule_has_no_footnote() -> None:
    text = str(Schedule.from_drive(cq.Register.chain(1, 5.0), cq.Drive(sweep())))
    assert text.startswith("Schedule: 1 atom, 3 µs, batch size 1\n")
    assert "depends on" not in text


def test_str_shortens_big_registers_batches_and_long_waveforms() -> None:
    register = cq.Register.chain(25, spacing=5.0)
    samples = torch.linspace(0.0, 1.0, 40, dtype=F64).expand(5, 40)
    drive = cq.GlobalDrive(
        amplitude=cq.sampled(0.1, samples),
        detuning=cq.constant(3.9, 0.0),
        phase=0.5,
    )
    weights = [1.0] + [0.0] * 24
    local_detuning = cq.LocalDetuning(weights, cq.constant(3.9, -2.0))
    text = str(Schedule.from_drive(register, cq.Drive(drive, local_detuning)))
    assert "batch size 5" in text
    assert "  … and 5 more atoms" in text
    assert "amplitude (pwl, rad/µs), batch rows 0-2 of 5:" in text
    assert "    … 10 more" in text
    assert text.count("\n  * t = ") == 30
    assert "local_detuning (pwl, rad/µs), weights 1, 0, 0" in text
    assert "    [0.0000, 3.9000)  0.5 rad  |  0.5 rad  |  0.5 rad" in text
    two = Schedule.from_drive(PAIR, cq.Drive(sweep(omega=torch.ones(2, dtype=F64))))
    assert "amplitude (pwl, rad/µs), batch rows 0-1:" in str(two)
